import tempfile
import unittest
from pathlib import Path

from chatbot import RentalBot
from storage import LocalStore


class SlotRobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bot = RentalBot(
            store=LocalStore(Path(cls.tmp.name) / "corrections.csv"),
            slang_store=LocalStore(Path(cls.tmp.name) / "slang.csv", columns=["slang", "meaning"]),
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_price_1_2k_and_bare_number_and_range(self):
        s1 = self.bot.find_slots("want studio in pj below 1.2k")
        self.assertEqual(s1["area"], "petaling jaya")
        self.assertEqual(s1["max_rent"], 1200)

        s2 = self.bot.find_slots("cheras 1000")
        self.assertEqual(s2["area"], "cheras")
        self.assertEqual(s2["max_rent"], 1000)

        s3 = self.bot.find_slots("wangsa maju 500到800")
        self.assertEqual(s3["area"], "wangsa maju")
        self.assertEqual(s3["min_rent"], 500)
        self.assertEqual(s3["max_rent"], 800)

    def test_university_landmarks_and_aliases(self):
        self.assertEqual(self.bot.find_slots("got room near TARUMT?")["area"], "setapak")
        self.assertEqual(self.bot.find_slots("nak cari bilik dkt sunway")["area"], "bandar sunway")
        self.assertEqual(self.bot.find_slots("PV13多少钱")["property"], "Platinum Lake PV 13")

    def test_fuzzy_area_typo_correction(self):
        s = self.bot.find_slots("setapk under 900")
        self.assertEqual(s["area"], "setapak")
        self.assertEqual(s["corrected_area"], ("setapk", "setapak"))

    def test_implicit_follow_up(self):
        r1 = self.bot.reply("Setapak under 900")
        r2 = self.bot.reply("要冷气", r1["context"])
        self.assertTrue(r2["follow_up"])
        self.assertEqual(r2["slots"]["area"], "setapak")
        self.assertIn("Air-Cond", r2["tags"])

    def test_intent_clash_and_smart_fallback(self):
        r1 = self.bot.reply("有靠近LRT的房吗 不要太贵")
        self.assertEqual(r1["intent"], "property_search")

        r2 = self.bot.reply("setapak有wifi吗")
        self.assertEqual(r2["intent"], "property_search")
        self.assertIn("Internet", r2["tags"])

        r3 = self.bot.reply("Mont Kiara under RM1100")
        self.assertIn("RM", r3["text"])


if __name__ == "__main__":
    unittest.main()