"""Fork: the Download source setting is Hugging Face only (privacy: no network beyond GitHub and Hugging Face), and Automatic measures nothing."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_source as D  # noqa: E402


class ForkDownloadSource(unittest.TestCase):
    def test_two_words_both_hugging_face(self):
        self.assertEqual(D.CHOICES, ("auto", "huggingface"))
        self.assertFalse(hasattr(D, "measure"), "nothing measures a host")
        self.assertFalse(hasattr(D, "choose"))

    def test_any_other_host_word_is_not_a_choice(self):
        self.assertEqual(D.effective("other-host", None), ("auto", "the default"))
        self.assertEqual(D.effective("hf", None)[0], "huggingface")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / D.FILE_NAME).write_text('{"download_source": "other-host"}', encoding="utf-8")
            self.assertIsNone(D.saved(d), "what an upstream build saved is ignored")
            self.assertEqual(D.effective(None, d), ("auto", "the default"))

    def test_save_and_default(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(D.effective(None, d), ("auto", "the default"))
            D.save(d, "huggingface")
            self.assertEqual(D.saved(d), "huggingface")
            with self.assertRaises(ValueError):
                D.save(d, "elsewhere")


if __name__ == "__main__":
    unittest.main()
