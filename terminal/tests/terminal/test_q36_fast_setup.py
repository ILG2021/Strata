"""Fork: the Qwen3.6 UD-IQ3_S file the engine runs is the setup-made -compact.gguf with its IQ4_XS downs as IQ4_NL (-fast.gguf,
tools/q36_fast_requant.py).  Setup makes it after the pinned steps and takes it as prepared on a rerun; the app makes the same file at the
first load of an older install and then removes -compact.gguf.  The two must agree on the name, or a rerun of setup downloads 15 GB again."""
from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SETUP = (ROOT / "setup.py").read_text(encoding="utf-8")
LOAD = (ROOT.parent / "app" / "host" / "server" / "native-control.mjs").read_text(encoding="utf-8")


class FastFile(unittest.TestCase):
    def test_setup_names_the_file_the_app_makes(self):
        conv = re.search(r'"converted": "(Qwen3\.6-35B-A3B-UD-IQ3_S-compact\.gguf)"', SETUP).group(1)
        fast = re.search(r'"fast": "([^"]+)"', SETUP).group(1)
        # the app's fastTarget: "-compact" taken off the stem, then "-fast.gguf"
        self.assertIn("stem.endsWith('-compact')?stem.slice(0,-'-compact'.length):stem)+'-fast.gguf'", LOAD)
        self.assertEqual(fast, conv[: -len("-compact.gguf")] + "-fast.gguf")

    def test_setup_takes_a_checked_fast_file_and_makes_it_after_the_pinned_steps(self):
        self.assertIn('fast_tool = ROOT / "tools" / "q36_fast_requant.py"', SETUP)
        self.assertIn('[sys.executable, str(fast_tool), "--check", str(p)]', SETUP)
        self.assertIn("if fast_ready or (conv and ready.exists()):", SETUP)    # no download asked for when it is there
        made = SETUP.index("run([sys.executable, str(fast_tool), str(ready), str(fast)])")
        pinned = SETUP.index('verify_sha256(ready, *fam["sha256"][conv])')
        self.assertLess(pinned, made, "the fast file is made from the checked -compact file")

    def test_the_bundle_carries_the_tool(self):
        pt = (ROOT.parent / "tools" / "packaging" / "package_terminal.py").read_text(encoding="utf-8")
        self.assertRegex(pt, r'INSTALLER_SCRIPTS = \([^)]*"q36_fast_requant"')
        self.assertTrue((ROOT / "tools" / "q36_fast_requant.py").exists())

    def test_ornith_is_a_size_of_the_qwen36_family_from_its_own_repository(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("setup_for_test", ROOT / "setup.py")
        self.assertIn('"Ornith-1.5-IQ3_S": {"about": "Ornith-1.5 coding fine-tune', SETUP)
        src = SETUP
        # the size's file and folder come from the tables, every other size from the family's pattern and folder
        self.assertIn('"file": ByModel("Qwen3.6-35B-A3B-{q}.gguf", {"Ornith-1.5-IQ3_S": "Ornith-1.5-35B-A3B-MTP.i1-IQ3_S.gguf"})', src)
        self.assertIn('"hf": ByFile(hf("unsloth/Qwen3.6-35B-A3B-MTP-GGUF"), {"Ornith-1.5-35B-A3B-MTP.i1-IQ3_S.gguf": hf("mradermacher/Ornith-1.5-35B-A3B-MTP-i1-GGUF")})', src)
        self.assertIn('"mradermacher/Ornith-1.5-35B-A3B-MTP-i1-GGUF": "a298048b9540a6ac95a22dcdfaf7d7037a6bc31f"', src)
        self.assertIn('"Ornith-1.5-35B-A3B-MTP.i1-IQ3_S.gguf": (15615415264, "932479bd7baff2af54c8ffb67d087ed99407e04e76316cd6d1723e827cc52aec")', src)
        # the classes behave as setup uses them
        ns: dict = {}
        exec(SETUP[SETUP.index("class ByModel(str):"):SETUP.index("        return self.table.get(other, str(self)) + other") +
                   len("        return self.table.get(other, str(self)) + other")], ns)
        f = ns["ByModel"]("Qwen3.6-35B-A3B-{q}.gguf", {"Ornith-1.5-IQ3_S": "O.gguf"})
        self.assertEqual((f.format(q="UD-IQ3_S"), f.format(q="Ornith-1.5-IQ3_S")), ("Qwen3.6-35B-A3B-UD-IQ3_S.gguf", "O.gguf"))
        h = ns["ByFile"]("https://x/u/", {"O.gguf": "https://x/m/"})
        self.assertEqual((h + "Q.gguf", h + "O.gguf"), ("https://x/u/Q.gguf", "https://x/m/O.gguf"))
        del spec

    def test_ornith_resolves_to_its_repository_and_its_pin(self):
        # what setup actually builds: the file name, the address in mradermacher's repository, and the pin download() finds there
        import setup
        fam = setup.OWN_PATH_FAMILIES["qwen36"]
        name = fam["file"].format(q="Ornith-1.5-IQ3_S")
        url = fam["hf"] + name
        self.assertEqual(name, "Ornith-1.5-35B-A3B-MTP.i1-IQ3_S.gguf")
        self.assertIn("/mradermacher/Ornith-1.5-35B-A3B-MTP-i1-GGUF/resolve/a298048b9540a6ac95a22dcdfaf7d7037a6bc31f/", url)
        self.assertEqual(setup.file_pin(url), fam["sha256"][name])
        # every other size: Unsloth's folder and pattern, as before
        self.assertEqual(fam["file"].format(q="UD-IQ3_S"), "Qwen3.6-35B-A3B-UD-IQ3_S.gguf")
        self.assertIn("/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/", fam["hf"] + "Qwen3.6-35B-A3B-UD-IQ3_S.gguf")

    def test_the_app_removes_only_setups_compact_file(self):
        self.assertIn(r"if(!/-compact\.gguf$/i.test(src))return;", LOAD)


if __name__ == "__main__":
    unittest.main()
