"""Fork: the Download source setting has no ModelScope (privacy: no network beyond GitHub and Hugging Face), and Automatic measures nothing."""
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

    def test_a_modelscope_choice_reads_as_hugging_face(self):
        self.assertEqual(D.effective("modelscope", None), ("huggingface", "this run's --source"))
        self.assertEqual(D.effective("ms", None)[0], "huggingface")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / D.FILE_NAME).write_text('{"download_source": "modelscope"}', encoding="utf-8")
            self.assertEqual(D.saved(d), "huggingface", "what an upstream build saved")
            self.assertEqual(D.effective(None, d), ("huggingface", "the Download source setting"))

    def test_save_and_default(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(D.effective(None, d), ("auto", "the default"))
            D.save(d, "huggingface")
            self.assertEqual(D.saved(d), "huggingface")
            D.save(d, "modelscope")                          # an old word is kept as what it means here
            self.assertEqual(D.saved(d), "huggingface")
            with self.assertRaises(ValueError):
                D.save(d, "elsewhere")


if __name__ == "__main__":
    unittest.main()
