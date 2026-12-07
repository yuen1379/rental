"""Teachable FAQ knowledge base for the KL & Selangor Rojak Rental Chatbot.

Handles long-tail rental questions that are outside the 14 fixed intents
(e.g. pet policy, short-term lease, early termination / burn deposit, gender-specific units),
and lets the team teach new Q&A pairs on the Review page.

Matching strategy:
  1. Human-taught FAQs (data/learned_faq.csv) are checked first so custom answers always win:
     - Exact phrase match (for short keyword triggers), OR
     - Character n-gram (2..4) cosine similarity >= 0.62 (handles typos and Rojak paraphrases).
  2. Built-in KL & Selangor rental FAQs (trilingual en / ms / ch).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from storage import LocalStore

FAQ_COLUMNS = ["question", "answer"]
MAX_QUESTION_LENGTH = 150
MAX_ANSWER_LENGTH = 500
SIMILARITY_THRESHOLD = 0.62

DEFAULT_FAQS = [
    {
        "topic": "pet_policy",
        "triggers": [
            "pet friendly", "pets allowed", "allow pets", "keep pet", "keep a pet",
            "pet", "pets", "cat", "cats", "dog", "dogs",
            "kucing", "anjing", "haiwan", "haiwan peliharaan",
            "宠物", "养猫", "养狗", "带猫", "带狗", "猫咪", "狗狗",
        ],
        "answers": {
            "en": "Pet policies depend on both the landlord and the condo management (JMB/MC). Most KL & Selangor condos restrict pets, so confirm in writing before paying any booking fee.",
            "ms": "Polisi haiwan peliharaan bergantung pada tuan rumah dan pihak pengurusan kondominium (JMB/MC). Kebanyakan kondo di KL & Selangor tidak membenarkan haiwan, jadi sahkan secara bertulis sebelum bayar deposit.",
            "ch": "是否允许养宠物取决于房东和公寓管理层（JMB/MC）。吉隆坡和雪兰莪大多数公寓限制养宠物，付定金前务必向房东书面确认。",
        },
    },
    {
        "topic": "short_term",
        "triggers": [
            "short term", "short-term", "3 months", "6 months", "3 month", "6 month",
            "three months", "six months", "3 bulan", "6 bulan", "sewa pendek", "sewa sekejap",
            "短租", "三个月", "3个月", "六个月", "6个月", "租半年",
        ],
        "answers": {
            "en": "Most rentals in KL & Selangor require a minimum 1-year tenancy. Short-term stays (3-6 months) are less common and usually cost more — ask the landlord if flexible terms are available.",
            "ms": "Kebanyakan sewa rumah di KL & Selangor memerlukan kontrak minimum 1 tahun. Sewa jangka pendek (3-6 bulan) agak terhad dan biasanya sedikit mahal — tanya tuan rumah jika mereka fleksibel.",
            "ch": "吉隆坡和雪兰莪的常规租约大多要求至少签 1 年。短租（3–6 个月）选择较少且租金通常略高，建议直接向房东确认是否接受短租。",
        },
    },
    {
        "topic": "early_termination",
        "triggers": [
            "cancel contract", "break contract", "cancel lease", "break lease",
            "early termination", "terminate early", "move out early", "early move out",
            "burn deposit", "forfeit deposit", "deposit hangus",
            "tamat awal", "batal kontrak", "keluar awal",
            "提前解约", "提前退租", "提前退房", "提前搬走", "违约", "扣押金", "没收押金",
        ],
        "answers": {
            "en": "Ending a tenancy early usually forfeits the security deposit unless your contract has a break clause or the landlord approves a replacement tenant. Check your signed tenancy agreement first.",
            "ms": "Menamatkan kontrak sewa lebih awal biasanya menyebabkan deposit hangus, kecuali perjanjian mempunyai klausa pelepasan atau tuan rumah bersetuju dengan penyewa ganti. Semak perjanjian sewa anda dahulu.",
            "ch": "提前解约通常会被没收押金（burn deposit），除非租约里有提前退租条款（break clause）或经房东同意找到转租人。请务必先核对已签署的租约条款。",
        },
    },
    {
        "topic": "gender_unit",
        "triggers": [
            "female only", "female unit", "all female", "girls only", "ladies only", "lady only",
            "male only", "male unit", "all male", "boys only",
            "perempuan sahaja", "lelaki sahaja", "unit perempuan", "bilik perempuan", "unit lelaki",
            "女生房", "限女生", "纯女生", "男生房", "限男生",
        ],
        "answers": {
            "en": "My listings table tracks whole units rather than gender-specific rooms. For a female-only or male-only setup, consider sharing a 2-3 room unit with friends or checking directly with the agent.",
            "ms": "Pangkalan data saya menyenaraikan unit penuh dan tidak menanda unit khas perempuan/lelaki. Jika mahu unit khas, anda boleh berkongsi unit 2-3 bilik bersama rakan atau sahkan dengan ejen.",
            "ch": "目前房源库记录的是整套单位，没有标注限女生或限男生。如果需要纯女生/纯男生居住环境，建议找朋友合租 2–3 房整套单位，或在联系中介时直接注明。",
        },
    },
]


def _phrase_regex(phrase):
    if phrase.isascii():
        return re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")
    return re.compile(re.escape(phrase))


class FAQStore:
    def __init__(self, store=None, data_dir=None):
        data_dir = Path(data_dir) if data_dir else Path(__file__).parent / "data"
        self.store = store or LocalStore(data_dir / "learned_faq.csv", columns=FAQ_COLUMNS)
        self.store_error = None
        self.vectorizer = HashingVectorizer(
            analyzer="char", ngram_range=(2, 4), n_features=2**14, norm="l2"
        )
        # Pre-compile built-in FAQ triggers once
        self._builtin = [
            (
                re.compile("|".join(_phrase_regex(t).pattern for t in sorted(item["triggers"], key=len, reverse=True))),
                item["answers"],
            )
            for item in DEFAULT_FAQS
        ]
        try:
            self.learned_faq = self.store.load()
        except Exception as error:
            self.store_error = f"Could not load taught FAQs: {error}"
            self.learned_faq = pd.DataFrame(columns=FAQ_COLUMNS)
        self.build_index()

    def latest_learned(self):
        """Newest answer for each taught question (a later answer replaces an earlier one)."""
        rows = self.learned_faq.reindex(columns=FAQ_COLUMNS).fillna("")
        rows = rows.assign(
            question=rows["question"].str.strip(),
            answer=rows["answer"].str.strip(),
        )
        rows = rows[(rows["question"] != "") & (rows["answer"] != "")]
        rows = rows.assign(_key=rows["question"].str.lower())
        return rows.drop_duplicates("_key", keep="last")[FAQ_COLUMNS].reset_index(drop=True)

    def build_index(self):
        """Build phrase matchers + character n-gram matrix for human-taught FAQs."""
        rows = self.latest_learned()
        self._questions = list(rows["question"])
        self._answers = list(rows["answer"])
        self._patterns = [_phrase_regex(q.lower()) for q in self._questions]
        if self._questions:
            self._matrix = self.vectorizer.transform([q.lower() for q in self._questions])
        else:
            self._matrix = None

    def lookup(self, message, lang="en", threshold=SIMILARITY_THRESHOLD):
        """Return (answer, confidence, source) or (None, 0.0, None) if no FAQ matches."""
        raw = str(message or "").strip().lower()
        if not raw:
            return None, 0.0, None

        # 1. Human-taught FAQs first (exact phrase match, then cosine similarity)
        for pattern, answer in zip(self._patterns, self._answers):
            if pattern.search(raw):
                return answer, 1.0, "taught"

        if self._matrix is not None:
            sims = cosine_similarity(self.vectorizer.transform([raw]), self._matrix)[0]
            best_idx = int(np.argmax(sims))
            best_score = float(sims[best_idx])
            if best_score >= threshold:
                return self._answers[best_idx], round(best_score, 2), "taught"

        # 2. Built-in KL & Selangor FAQs
        for pattern, answers in self._builtin:
            if pattern.search(raw):
                return answers.get(lang, answers["en"]), 0.95, "builtin"

        return None, 0.0, None

    def teach(self, question, answer, save=True):
        """Teach a new custom Q&A pair (or update an existing one)."""
        question = re.sub(r"\s+", " ", str(question).strip())
        answer = str(answer).strip()
        if not question or not answer:
            raise ValueError("Type both the question/keyword and the answer.")
        if len(question) > MAX_QUESTION_LENGTH:
            raise ValueError(f"Keep the question under {MAX_QUESTION_LENGTH} characters.")
        if len(answer) > MAX_ANSWER_LENGTH:
            raise ValueError(f"Keep the answer under {MAX_ANSWER_LENGTH} characters.")

        saved = True
        if save:
            try:
                self.store.append_row({"question": question, "answer": answer})
                self.store_error = None
            except Exception as error:
                saved = False
                self.store_error = f"Could not save the FAQ: {error}"

        new_row = pd.DataFrame([{"question": question, "answer": answer}])
        self.learned_faq = pd.concat([self.learned_faq, new_row], ignore_index=True)
        self.build_index()
        return saved