import tempfile
import unittest
from pathlib import Path

from faq import FAQ_COLUMNS, FAQStore
from storage import LocalStore


class FAQTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = LocalStore(Path(self.tmp.name) / "learned_faq.csv", columns=FAQ_COLUMNS)
        self.faq = FAQStore(store=self.store)

    def tearDown(self):
        self.tmp.cleanup()

    def test_builtin_faqs_in_three_languages(self):
        ans_ms, conf, src = self.faq.lookup("boleh bawak kucing tak? pet friendly", lang="ms")
        self.assertEqual(src, "builtin")
        self.assertIn("haiwan peliharaan", ans_ms)

        ans_ch, _, _ = self.faq.lookup("可以短租三个月吗", lang="ch")
        self.assertIn("短租", ans_ch)

        ans_en, _, _ = self.faq.lookup("what if I break contract and burn deposit?", lang="en")
        self.assertIn("forfeits the security deposit", ans_en)

        ans_gender, _, _ = self.faq.lookup("有没有女生房 female unit setapak", lang="ch")
        self.assertIn("整套单位", ans_gender)

    def test_teach_faq_persists_matches_paraphrase_and_overrides(self):
        self.assertTrue(
            self.faq.teach(
                "can foreigners rent condo in KL?",
                "Yes, foreigners can rent with a valid passport and visa.",
            )
        )
        # change "foreigner" to "foreignerS" and "KL" to "Selangor"
        ans, conf, src = self.faq.lookup("can foreigner rent condo in selangor?", lang="en")
        self.assertEqual(src, "taught")
        self.assertGreaterEqual(conf, 0.62)
        self.assertIn("passport", ans)

        # restart the FAQStore to simulate a new session
        reloaded = FAQStore(store=self.store)
        ans2, _, src2 = reloaded.lookup("can foreigners rent condo in KL?", lang="en")
        self.assertEqual(src2, "taught")
        self.assertIn("passport", ans2)

        # update the answer for the same question
        self.assertTrue(reloaded.teach("can foreigners rent condo in KL?", "Updated foreigner policy."))
        ans3, _, _ = reloaded.lookup("can foreigners rent condo in KL?", lang="en")
        self.assertEqual(ans3, "Updated foreigner policy.")

    def test_normal_searches_do_not_false_trigger_faq(self):
        self.faq.teach("can foreigners rent condo in KL?", "Yes, with valid visa.")
        self.faq.teach("parking kena bayar extra tak?", "Usually 1 bay is included.")

        for query in [
            "Ada rumah dekat Cheras bawah RM1500 tak?",
            "Want condo in PJ below 1.2k with air-cond",
            "Setapak RM900",
            "deposit berapa?",
            "ada parking tak dekat cheras?",
            "setapak有wifi吗",
        ]:
            ans, _, src = self.faq.lookup(query, lang="en")
            self.assertIsNone(ans, f"Unexpected FAQ match for: {query} (src={src})")


if __name__ == "__main__":
    unittest.main()