import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["PATH"] = str(Path(sys.executable).absolute().parent) + os.pathsep + os.environ.get("PATH", "")
from TTS.tts.utils.text.cleaners import vietnamese_cleaners
from TTS.config import load_config
from TTS.tts.utils.text.tokenizer import TTSTokenizer

class TextTests(unittest.TestCase):
    def test_cleaner(self):
        self.assertEqual(vietnamese_cleaners(""), "")
        self.assertEqual(vietnamese_cleaners("Xin chào, tôi có 12 quyển sách."), "xin chào, tôi có mười hai quyển sách.")
        self.assertEqual(vietnamese_cleaners("Hà Nội, VIỆT NAM."), "hà nội, việt nam.")

    def test_checkpoint_config_tokenizes_with_espeak(self):
        config = load_config(ROOT / "vits_engine/configs/vits_vi.json")
        tokenizer, _ = TTSTokenizer.init_from_config(config)
        self.assertTrue(tokenizer.use_phonemes)
        self.assertTrue(tokenizer.text_to_ids("Xin chào, đây là tiếng Việt.", language="vi"))
        self.assertFalse(tokenizer.not_found_characters)
