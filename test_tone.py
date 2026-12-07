import tempfile
import unittest
from pathlib import Path

from chatbot import RentalBot
from storage import LocalStore
from tone import TONE_COLUMNS, ToneDetector


class ToneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = LocalStore(Path(self.tmp.name) / "learned_tone.csv", columns=TONE_COLUMNS)
        self.detector = ToneDetector(store=self.store)

    def tearDown(self):
        self.tmp.cleanup()

    def test_detect_default_tones(self):
        self.assertEqual(self.detector.detect("room in Setapak under RM900"), "neutral")
        self.assertEqual(self.detector.detect("bro cari bilik murah lah"), "casual")
        self.assertEqual(self.detector.detect("urgent nak masuk esok!!"), "urgent")
        self.assertEqual(self.detector.detect("mahal gila wei???"), "frustrated")
        self.assertEqual(self.detector.detect("太贵了 没钱啊"), "frustrated")

    def test_teach_new_tone_persists_and_overrides(self):
        self.assertEqual(self.detector.detect("koyak rent here"), "neutral")
        self.assertTrue(self.detector.teach("koyak", "frustrated"))
        self.assertEqual(self.detector.detect("koyak rent here"), "frustrated")

        reloaded = ToneDetector(store=self.store)
        self.assertEqual(reloaded.detect("koyak rent here"), "frustrated")

        self.assertTrue(reloaded.teach("koyak", "casual"))
        self.assertEqual(reloaded.detect("koyak rent here"), "casual")

    def test_chatbot_applies_tone_prefix_and_returns_tone(self):
        
        bot = RentalBot(
            store=LocalStore(Path(self.tmp.name) / "corrections.csv"),
            slang_store=LocalStore(Path(self.tmp.name) / "slang.csv", columns=["slang", "meaning"]),
            tone_store=self.store,
        )
        res = bot.reply("bro ada bilik dekat Setapak bawah RM900 lah")
        self.assertEqual(res["tone"], "casual")
        self.assertTrue(res["text"].startswith("Boleh je geng"))

        res_urgent = bot.reply("urgent need room in Setapak under RM900!!")
        self.assertEqual(res_urgent["tone"], "urgent")
        self.assertTrue(res_urgent["text"].startswith("Got it"))


if __name__ == "__main__":
    unittest.main()
