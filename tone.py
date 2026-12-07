"""Tone of voice detection and learning for the Rojak Rental Chatbot.

Tones supported:
  - neutral    : normal question
  - casual     : friendly / local Malaysian Rojak particles (bro, lah, wei, 啦)
  - urgent     : user needs a place quickly (urgent, asap, cepat, 急, !!)
  - frustrated : stressed about price or searching (mahal gila, takde duit, 太贵, ???)

New tone phrases can be taught on the Review page and are saved in data/learned_tone.csv
(or on the GitHub app-data branch), using the same storage pattern as learned_slang.csv.
"""
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from storage import LocalStore

TONE_LIST = ["neutral", "casual", "urgent", "frustrated"]
TEACHABLE_TONES = ["casual", "urgent", "frustrated"]
TONE_COLUMNS = ["phrase", "tone"]
MAX_PHRASE_LENGTH = 40

# the priority when multiple tones are detected in the same message: frustrated > urgent > casual
TONE_PRIORITY = {"frustrated": 3, "urgent": 2, "casual": 1}

DEFAULT_TONE_WORDS = {
    # urgent
    "urgent": "urgent",
    "asap": "urgent",
    "immediately": "urgent",
    "right now": "urgent",
    "today": "urgent",
    "tonight": "urgent",
    "tomorrow": "urgent",
    "cepat": "urgent",
    "segera": "urgent",
    "hari ini": "urgent",
    "esok": "urgent",
    "sekarang": "urgent",
    "急": "urgent",
    "紧急": "urgent",
    "马上": "urgent",
    "尽快": "urgent",
    "赶着": "urgent",
    # frustrated / budget-stressed
    "mahal gila": "frustrated",
    "mahal sangat": "frustrated",
    "too expensive": "frustrated",
    "so expensive": "frustrated",
    "takde duit": "frustrated",
    "no money": "frustrated",
    "broke": "frustrated",
    "siao": "frustrated",
    "geram": "frustrated",
    "annoying": "frustrated",
    "susah gila": "frustrated",
    "太贵": "frustrated",
    "好贵": "frustrated",
    "贵死": "frustrated",
    "没钱": "frustrated",
    "烦死": "frustrated",
    "崩溃": "frustrated",
    "很难找": "frustrated",
    # casual / local rojak
    "bro": "casual",
    "boss": "casual",
    "bossku": "casual",
    "sis": "casual",
    "wei": "casual",
    "weh": "casual",
    "lah": "casual",
    "la": "casual",
    "leh": "casual",
    "lor": "casual",
    "meh": "casual",
    "mah": "casual",
    "geng": "casual",
    "mantap": "casual",
    "兄弟": "casual",
    "大佬": "casual",
    "啦": "casual",
    "咯": "casual",
    "呗": "casual",
}


class ToneDetector:
    def __init__(self, store=None, data_dir=None):
        data_dir = Path(data_dir) if data_dir else Path(__file__).parent / "data"
        self.store = store or LocalStore(data_dir / "learned_tone.csv", columns=TONE_COLUMNS)
        self.store_error = None
        try:
            self.learned_tone = self.store.load()
        except Exception as error:
            self.store_error = f"Could not load taught tone words: {error}"
            self.learned_tone = pd.DataFrame(columns=TONE_COLUMNS)
        self.build_matcher()

    def latest_learned(self):
        """Newest tone for each taught phrase (a later entry replaces an earlier one)."""
        rows = self.learned_tone.reindex(columns=TONE_COLUMNS).fillna("")
        rows = rows.assign(
            phrase=rows["phrase"].str.lower().str.strip(),
            tone=rows["tone"].str.lower().str.strip(),
        )
        rows = rows[(rows["phrase"] != "") & (rows["tone"].isin(TEACHABLE_TONES))]
        return rows.drop_duplicates("phrase", keep="last")

    def build_matcher(self):
        """Combine built-in tone words with human-taught tone words."""
        vocab = dict(DEFAULT_TONE_WORDS)
        for row in self.latest_learned().itertuples():
            vocab[row.phrase] = row.tone

        pieces = []
        for phrase in sorted(vocab, key=len, reverse=True):
            if phrase.isascii():
                pieces.append(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")
            else:
                pieces.append(re.escape(phrase))
        self.vocab = vocab
        self.pattern = re.compile("|".join(pieces)) if pieces else None

    def detect(self, message):
        """Return one of: 'neutral', 'casual', 'urgent', 'frustrated'."""
        raw = str(message or "").strip()
        if not raw:
            return "neutral"

        scores = Counter()
        lowered = raw.lower()
        if self.pattern:
            for match in self.pattern.finditer(lowered):
                tone = self.vocab.get(match.group(0))
                if tone:
                    scores[tone] += 1

        # 标点情绪特征：在标点被清洗前检查原始消息
        if re.search(r"(\?\?|\?!|!\?|？？|！？|？！)", raw):
            scores["frustrated"] += 1
        if re.search(r"(!!|！！)", raw):
            scores["urgent"] += 1

        if not scores:
            return "neutral"
        return max(scores, key=lambda t: (scores[t], TONE_PRIORITY.get(t, 0)))

    def teach(self, phrase, tone, save=True):
        """Teach a new tone phrase, e.g. teach('koyak', 'frustrated')."""
        phrase = re.sub(r"\s+", " ", str(phrase).lower().strip())
        tone = str(tone).lower().strip()
        if not phrase:
            raise ValueError("Type a word or short phrase first.")
        if len(phrase) > MAX_PHRASE_LENGTH:
            raise ValueError(f"Keep the phrase under {MAX_PHRASE_LENGTH} characters.")
        if tone not in TEACHABLE_TONES:
            raise ValueError(f"Unknown tone. Choose from: {TEACHABLE_TONES}")

        saved = True
        if save:
            try:
                self.store.append_row({"phrase": phrase, "tone": tone})
                self.store_error = None
            except Exception as error:
                saved = False
                self.store_error = f"Could not save the tone word: {error}"

        new_row = pd.DataFrame([{"phrase": phrase, "tone": tone}])
        self.learned_tone = pd.concat([self.learned_tone, new_row], ignore_index=True)
        self.build_matcher()
        return saved