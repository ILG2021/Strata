"""tools/q36_fast_requant.py: IQ4_XS against ggml's scalar loop, the IQ4_XS -> IQ4_NL rewrite keeping every code and value,
and a whole conversion of a small synthetic qwen35moe GGUF.  No GPU, no download.

    python -m unittest tools.test_q36_fast_requant
"""
from __future__ import annotations

import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import q36_fast_requant as F  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from test_q36_mtp_requant import _s, random_blocks, write_gguf  # noqa: E402

KV = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def f16(b: bytes) -> float:
    return float(np.frombuffer(b, "<f2")[0])


def ref_iq4_xs(blk: bytes) -> list[float]:
    """ggml-quants.c dequantize_row_iq4_xs, one block."""
    d = f16(blk[0:2])
    scales_h = struct.unpack("<H", blk[2:4])[0]
    scales_l, qs = blk[4:8], blk[8:136]
    y = []
    for ib in range(8):
        ls = ((scales_l[ib // 2] >> 4 * (ib % 2)) & 0xF) | (((scales_h >> 2 * ib) & 3) << 4)
        dl = d * (ls - 32)
        q = qs[16 * ib:16 * ib + 16]
        y += [dl * KV[q[j] & 0xF] for j in range(16)] + [dl * KV[q[j] >> 4] for j in range(16)]
    return y


def iq4_xs_blocks(rng, n: int) -> np.ndarray:
    b = random_blocks(rng, n, 136, [0])
    b[:, 0:2] = (rng.uniform(1e-4, 2e-2, n)).astype("<f2").view(np.uint8).reshape(-1, 2)   # a realistic d
    return b


class IQ3S(unittest.TestCase):
    def test_iq3_s_codes_are_gguf_pys_values(self):
        q = F.gguf_quants()
        q.IQ3_S.init_grid()
        rng = np.random.default_rng(7)
        b = random_blocks(rng, 300, 110, [0])
        b[:, 0:2] = rng.uniform(1e-4, 3e-3, 300).astype("<f2").view(np.uint8).reshape(-1, 2)
        np.testing.assert_array_equal(F.dequant_iq3_s(b), q.IQ3_S.dequantize_blocks(b.copy()).reshape(-1).astype(np.float32))

    def test_q5_0_keeps_every_value(self):
        # gguf-py's own Q5_0 dequantizer reads what was written: the IQ3_S values, the fp16 rounding of db aside
        q = F.gguf_quants()
        rng = np.random.default_rng(8)
        b = random_blocks(rng, 400, 110, [0])
        b[:, 0:2] = rng.uniform(1e-4, 3e-3, 400).astype("<f2").view(np.uint8).reshape(-1, 2)
        x = F.dequant_iq3_s(b).reshape(-1, 32)
        q5 = F.iq3_s_to_q5_0(b)
        self.assertEqual(q5.shape, (3200, 22))
        y = q.Q5_0.dequantize_blocks(q5.copy()).reshape(-1, 32)
        np.testing.assert_array_equal(y, F.dequant_q5_0(q5).reshape(-1, 32))
        bound = np.abs(x).max(1, keepdims=True) * 2.0 ** -11
        self.assertTrue(np.all(np.abs(x - y) <= bound + 1e-12))
        # the integers themselves: q - 16 is the odd m of IQ3_S
        db, m = F.iq3_s_codes(b)
        np.testing.assert_array_equal(np.round(y / db.reshape(-1, 1).astype(np.float16).astype(np.float32)), m.reshape(-1, 32))


class Formats(unittest.TestCase):
    def test_iq4_xs_matches_ggml(self):
        rng = np.random.default_rng(1)
        b = iq4_xs_blocks(rng, 50)
        got = F.dequant_iq4_xs(b).reshape(50, 256)
        for i in range(50):
            np.testing.assert_allclose(got[i], ref_iq4_xs(b[i].tobytes()), rtol=0, atol=0)

    def test_iq4_nl_keeps_every_code_and_value(self):
        rng = np.random.default_rng(2)
        b = iq4_xs_blocks(rng, 200)
        nl = F.iq4_xs_to_iq4_nl(b)
        self.assertEqual(nl.shape, (1600, 18))
        # the codes are copied byte for byte, eight 16-byte groups a block
        np.testing.assert_array_equal(nl[:, 2:18].reshape(200, 128), b[:, 8:136])
        x, y = F.dequant_iq4_xs(b).reshape(200, 256), F.dequant_iq4_nl(nl).reshape(200, 256)
        # the only change: the 32-value scale d * (ls - 32) rounded to fp16, <= 2^-11 of it (and a value <= 127 of the scale)
        scale = np.abs(F.iq4_xs_scales(b)).repeat(32, 1)
        self.assertTrue(np.all(np.abs(x - y) <= scale * 127 * 2.0 ** -11 + 1e-12))
        self.assertLess(np.abs(x - y).max() / np.abs(x).max(), 1e-3)

    def test_zero_scale(self):
        b = np.zeros((3, 136), np.uint8)
        self.assertTrue(np.all(F.dequant_iq4_nl(F.iq4_xs_to_iq4_nl(b)) == F.dequant_iq4_xs(b)))


class WholeFile(unittest.TestCase):
    E, FF, EMB = 2, 256, 512        # tiny: 2 experts, gate/up [512, 256, 2], down [256, 512, 2]

    def make(self, d: pathlib.Path, layers, dup_key=True, small_iq3_s=False, name="in.gguf") -> pathlib.Path:
        rng = np.random.default_rng(3)
        geom = {12: 144, 13: 176, 22: 82, 23: 136, 20: 18, 21: 110, 18: 98, 6: 22}
        f16_at = {12: [0, 2], 13: [0, 2], 22: [0], 23: [0], 20: [0], 21: [0], 18: [0], 6: [0]}

        def blocks(typ, n_vals):
            if typ == 23:
                return iq4_xs_blocks(rng, n_vals // 256).tobytes()
            be = 32 if typ in (20, 6) else 256
            return random_blocks(rng, n_vals // be, geom[typ], f16_at[typ]).tobytes()

        kv = [("general.architecture", 8, _s("qwen35moe")),
              ("qwen35moe.block_count", 4, struct.pack("<I", len(layers))),
              ("qwen35moe.nextn_predict_layers", 4, struct.pack("<I", 1)),
              ("strata.q36.mtp_requant", 8, _s("first pass")),
              ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _s("a") + _s("b"))]
        if dup_key:
            kv.append(("strata.q36.mtp_requant", 8, _s("second pass")))   # what q36_mtp_requant's two passes leave
        t = [("token_embd.weight", [self.EMB, 4], 0, rng.normal(size=self.EMB * 4).astype("<f4").tobytes())]
        for layer, (g, u, dn) in enumerate(layers):
            n = self.EMB * self.FF * self.E
            t.append((f"blk.{layer}.ffn_gate_exps.weight", [self.EMB, self.FF, self.E], g, blocks(g, n)))
            t.append((f"blk.{layer}.ffn_up_exps.weight", [self.EMB, self.FF, self.E], u, blocks(u, n)))
            t.append((f"blk.{layer}.ffn_down_exps.weight", [self.FF, self.EMB, self.E], dn, blocks(dn, n)))
            if small_iq3_s:                             # mradermacher's Ornith: ssm_alpha / ssm_beta as IQ3_S, a big matrix as IQ3_S too
                t.append((f"blk.{layer}.ssm_alpha.weight", [self.EMB, 32], 21, blocks(21, self.EMB * 32)))
                t.append((f"blk.{layer}.ssm_out.weight", [self.EMB, self.EMB], 21, blocks(21, self.EMB * self.EMB)))
        t.append(("output_norm.weight", [self.EMB], 0, np.ones(self.EMB, "<f4").tobytes()))
        p = d / name
        write_gguf(p, kv, t)
        return p

    def test_converts_the_iq4_xs_downs_only(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            # layer 0: UD-IQ3_S's IQ2_S / IQ4_XS; layer 1: IQ2_S / Q6_K-like already fast (Q5_K here); layer 2: the MTP block's Q4_K / Q5_K
            src = self.make(d, [(22, 22, 23), (22, 22, 13), (12, 12, 13)])
            self.assertEqual(F.check(src)[0], 1)
            out = d / "out.gguf"
            r = F.run(src, out)
            self.assertEqual((r["converted"], r["slow"]), (1, []))
            self.assertEqual(F.check(out)[0], 0)
            a, b = GGUFFile(src), GGUFFile(out)
            self.assertEqual([t.name for t in a.tensors], [t.name for t in b.tensors])
            types = {t.name: t.type_id for t in b.tensors}
            self.assertEqual(types["blk.0.ffn_down_exps.weight"], 20)
            self.assertEqual(types["blk.0.ffn_gate_exps.weight"], 22)
            self.assertEqual(types["blk.1.ffn_down_exps.weight"], 13)
            # metadata: the duplicated key once (its last value), this tool's note, the rest kept
            self.assertEqual(b.metadata["strata.q36.mtp_requant"], "second pass")
            self.assertIn("blk.0.ffn_down_exps.weight: IQ4_XS -> IQ4_NL", b.metadata[F.KEY])
            self.assertEqual(b.metadata["tokenizer.ggml.tokens"], ["a", "b"])
            _head, spans, _end = F._kv_spans(out)
            keys = [k for k, _v in spans]
            self.assertEqual(len(keys), len(set(keys)))
            # every unchanged tensor byte for byte
            ra, rb = src.read_bytes(), out.read_bytes()
            for ta, tb in zip(a.tensors, b.tensors):
                if ta.name == "blk.0.ffn_down_exps.weight":
                    continue
                n = F._nbytes(ta.type_id, ta.shape)
                self.assertEqual(ra[a.data_start + ta.offset:][:n], rb[b.data_start + tb.offset:][:n], ta.name)
            # the converted one: its values
            ta = next(t for t in a.tensors if t.name == "blk.0.ffn_down_exps.weight")
            tb = next(t for t in b.tensors if t.name == "blk.0.ffn_down_exps.weight")
            x = F.dequant_iq4_xs(np.frombuffer(ra[a.data_start + ta.offset:][:F._nbytes(23, ta.shape)], np.uint8))
            y = F.dequant_iq4_nl(np.frombuffer(rb[b.data_start + tb.offset:][:F._nbytes(20, tb.shape)], np.uint8))
            self.assertLess(np.abs(x - y).max() / np.abs(x).max(), 1e-3)

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            src = self.make(d, [(22, 22, 23), (12, 12, 13)])
            F.run(src, d / "a.gguf")
            F.run(src, d / "b.gguf")
            self.assertEqual((d / "a.gguf").read_bytes(), (d / "b.gguf").read_bytes())

    def test_q4_k_down_becomes_q5_k_and_unconvertible_layers_are_reported(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            # layer 0: a Q4_K down (exact to Q5_K); layer 1: an IQ3_XXS down (no conversion here: left, reported)
            src = self.make(d, [(22, 22, 12), (22, 22, 18), (12, 12, 13)], dup_key=False)
            r = F.run(src, d / "out.gguf")
            self.assertEqual((r["converted"], r["slow"]), (1, [1]))
            types = {t.name: t.type_id for t in GGUFFile(d / "out.gguf").tensors}
            self.assertEqual(types["blk.0.ffn_down_exps.weight"], 13)
            self.assertEqual(types["blk.1.ffn_down_exps.weight"], 18)

    def test_fused_iq_downs_leave_the_i_quant_downs_and_convert_a_q4_k_down(self):
        # fork (2026-12-06): every card sm_80+, the engine's fused kernels read IQ4_XS / IQ3_S / IQ3_XXS downs as they are (--fused-iq-downs)
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            src = self.make(d, [(22, 22, 23), (22, 22, 21), (22, 22, 18), (22, 22, 12), (12, 12, 13)], dup_key=False)
            code, info = F.check(src, fused_iq_downs=True)
            self.assertEqual((code, info["convert"], info["slow"]), (1, 1, []))
            r = F.run(src, d / "out.gguf", fused_iq_downs=True)
            self.assertEqual((r["converted"], r["slow"]), (1, []))
            types = {t.name: t.type_id for t in GGUFFile(d / "out.gguf").tensors}
            self.assertEqual([types[f"blk.{i}.ffn_down_exps.weight"] for i in range(4)], [23, 21, 18, 13])
            only_iq = self.make(d, [(22, 22, 23), (22, 22, 21)], dup_key=False, name="iq.gguf")
            self.assertEqual(F.check(only_iq, fused_iq_downs=True)[0], 0, "UD-IQ3_S on an RTX 30+: nothing to convert")
            self.assertEqual(F.check(only_iq)[0], 1, "the same file for an RTX 20 card: converted as before")

    def test_iq3_s_downs_become_q5_0_in_worker_processes(self):
        # mradermacher's Ornith IQ3_S: IQ3_S everywhere, the MTP block too; the downs become Q5_0 (the same values), gate / up stay
        import os
        from unittest import mock
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"STRATA_REQUANT_WORKERS": "2"}):
            d = pathlib.Path(td)
            src = self.make(d, [(21, 21, 21), (21, 21, 21)], dup_key=False)
            r = F.run(src, d / "out.gguf")
            self.assertEqual((r["converted"], r["slow"]), (2, []))
            self.assertEqual(F.check(d / "out.gguf")[0], 0)
            b = GGUFFile(d / "out.gguf")
            types = {t.name: t.type_id for t in b.tensors}
            self.assertEqual((types["blk.0.ffn_gate_exps.weight"], types["blk.0.ffn_down_exps.weight"]), (21, 6))
            self.assertIn("blk.1.ffn_down_exps.weight: IQ3_S -> Q5_0", b.metadata[F.KEY])
            # the values (the fp16 rounding of db aside), and the same file from one process
            a = GGUFFile(src)
            ra, rb = src.read_bytes(), (d / "out.gguf").read_bytes()
            ta = next(t for t in a.tensors if t.name == "blk.0.ffn_down_exps.weight")
            tb = next(t for t in b.tensors if t.name == "blk.0.ffn_down_exps.weight")
            x = F.dequant_iq3_s(np.frombuffer(ra[a.data_start + ta.offset:][:F._nbytes(21, ta.shape)], np.uint8)).reshape(-1, 256)
            y = F.dequant_q5_0(np.frombuffer(rb[b.data_start + tb.offset:][:F._nbytes(6, tb.shape)], np.uint8)).reshape(-1, 256)
            self.assertTrue(np.all(np.abs(x - y) <= np.abs(x).max(1, keepdims=True) * 2.0 ** -11 + 1e-12))
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"STRATA_REQUANT_WORKERS": "1"}):
            d2 = pathlib.Path(td)
            src2 = self.make(d2, [(21, 21, 21), (21, 21, 21)], dup_key=False)
            F.run(src2, d2 / "one.gguf")
            self.assertEqual((d2 / "one.gguf").read_bytes(), rb, "workers or not, the same bytes")

    def test_iq3_s_tensors_the_engine_widens_become_f32_and_an_older_output_is_converted_in_place(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            src = self.make(d, [(21, 21, 21)], dup_key=False, small_iq3_s=True)
            a = GGUFFile(src)
            # what an older tool wrote: the downs done, ssm_alpha left as IQ3_S (the engine stopped at it)
            p = F.plan(a)
            self.assertEqual(p["convert"], {"blk.0.ffn_down_exps.weight": 6, "blk.0.ssm_alpha.weight": 0})
            out = d / "x-fast.gguf"
            F.run(src, out)
            b = GGUFFile(out)
            types = {t.name: t.type_id for t in b.tensors}
            self.assertEqual((types["blk.0.ssm_alpha.weight"], types["blk.0.ssm_out.weight"]), (0, 21))   # the big matrix stays (MMVQ takes it)
            ta = next(t for t in a.tensors if t.name == "blk.0.ssm_alpha.weight")
            tb = next(t for t in b.tensors if t.name == "blk.0.ssm_alpha.weight")
            ra, rb = src.read_bytes(), out.read_bytes()
            x = F.dequant_iq3_s(np.frombuffer(ra[a.data_start + ta.offset:][:F._nbytes(21, ta.shape)], np.uint8))
            y = np.frombuffer(rb[b.data_start + tb.offset:][:F._nbytes(0, tb.shape)], "<f4")
            np.testing.assert_array_equal(x, y)
            self.assertEqual(F.check(out)[0], 0)
            # in place: an output that still has something to convert is rewritten under its own name (.part, checked, replaced)
            old = self.make(d, [(21, 21, 6)], dup_key=False, small_iq3_s=True, name="old-fast.gguf")
            self.assertEqual(F.plan(GGUFFile(old))["convert"], {"blk.0.ssm_alpha.weight": 0})
            r = F.run(old, old)
            self.assertEqual(r["converted"], 1)
            self.assertEqual(F.check(old)[0], 0)
            self.assertFalse((d / "old-fast.gguf.part").exists())
            self.assertEqual(sorted(x.name for x in d.iterdir()), ["in.gguf", "old-fast.gguf", "x-fast.gguf"])

    def test_nothing_to_do_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            src = self.make(d, [(22, 22, 13), (12, 12, 13)])
            self.assertEqual(F.check(src)[0], 0)
            self.assertEqual(F.run(src, d / "out.gguf")["converted"], 0)
            self.assertFalse((d / "out.gguf").exists())

    def test_not_qwen36(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "x.gguf"
            write_gguf(p, [("general.architecture", 8, _s("llama"))], [("a", [32], 0, b"\0" * 128)])
            self.assertEqual(F.check(p)[0], 2)


if __name__ == "__main__":
    unittest.main()
