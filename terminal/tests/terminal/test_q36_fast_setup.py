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

    def test_ornith_is_gone(self):
        # fork (owner, 2026-12-05): the Ornith-1.5 size and its repository were removed; every Qwen3.6 size is Unsloth's
        import setup
        fam = setup.OWN_PATH_FAMILIES["qwen36"]
        self.assertNotIn("ornith", SETUP.lower())
        self.assertEqual(fam["file"].format(q="UD-IQ3_S"), "Qwen3.6-35B-A3B-UD-IQ3_S.gguf")
        self.assertIn("/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/", fam["hf"] + "Qwen3.6-35B-A3B-UD-IQ3_S.gguf")

    def test_the_app_removes_only_setups_compact_file(self):
        self.assertIn(r"if(!/-compact\.gguf$/i.test(src))return;", LOAD)


if __name__ == "__main__":
    unittest.main()
