"""KL & Selangor Rojak rental chatbot (logic only, no web page).

The Streamlit page in app.py imports RentalBot from this file.
Pipeline: message -> language -> slang normalisation -> intent (TF-IDF + Logistic Regression)
          -> details (property, area, budget, rooms, bathrooms, furnishing, facilities)
          -> listing search or a reply template.
"""
import os
import re
from collections import Counter
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from replies import (HEADER_HIGH, REPLIES, HEADER, NO_RESULT, DEPOSIT_ESTIMATE,
                     INTENT_LIST, TONE_PREFIX, AUTO_CORRECT_NOTE, RELAXED_BUDGET, RELAXED_TAGS)
from tone import ToneDetector
from storage import LocalStore
from faq import FAQStore

DATA_DIR = Path(__file__).parent / "data"
MAX_CORRECTION_LENGTH = 300       # longer messages are cut, to keep the saved file tidy
SLANG_COLUMNS = ["slang", "meaning"]  # the file of slang words people taught the bot
MAX_SLANG_LENGTH = 40

MALAY_WORDS = {"ada", "tak", "boleh", "berapa", "dekat", "nak", "untuk", "ni", "tu",
               "saya", "bilik", "sewa", "rumah", "bawah", "yang", "dengan", "kat",
               "tidak", "apa", "bila", "macam", "kena", "ke"}

# words people use -> the facility name used in the listings table.
# Many Chinese and slang words are already changed by the slang dictionary first,
# for example 游泳池 -> swimming pool, 车位 -> parking, cp -> parking.
FACILITY_WORDS = {"air cond": "Air-Cond", "aircond": "Air-Cond", "air-cond": "Air-Cond",
                  "冷气": "Air-Cond",
                  "washing machine": "Washing Machine", "mesin basuh": "Washing Machine",
                  "洗衣机": "Washing Machine",
                  "cooking": "Cooking Allowed", "masak": "Cooking Allowed",
                  "煮食": "Cooking Allowed",
                  "internet": "Internet", "wifi": "Internet", "网络": "Internet",
                  "lrt": "Near KTM/LRT", "ktm": "Near KTM/LRT", "mrt": "Near KTM/LRT",
                  "station": "Near KTM/LRT", "stesen": "Near KTM/LRT", "车站": "Near KTM/LRT", "地铁": "Near KTM/LRT",
                  "swimming pool": "Swimming Pool", "kolam renang": "Swimming Pool",
                  "gymnasium": "Gymnasium", "gim": "Gymnasium",
                  "parking": "Parking", "parkir": "Parking", "letak kereta": "Parking",
                  "security": "Security", "guard": "Security", "pengawal": "Security",
                  "keselamatan": "Security", "保安": "Security",
                  "lift": "Lift", "minimart": "Minimart", "playground": "Playground",
                  "sauna": "Sauna", "tennis": "Tennis Court", "squash": "Squash Court",
                  "bbq": "Barbeque area", "barbeque": "Barbeque area"}

# furnishing words after slang normalisation (ff -> fully furnished, 全家私 -> fully furnished, ...)
FURNISHED_WORDS = {"fully furnished": "Fully Furnished", "partially furnished": "Partially Furnished",
                   "not furnished": "Not Furnished"}

# property type words after slang normalisation (condo -> condominium, 公寓 -> apartment, ...)
PROPERTY_TYPE_WORDS = {
    "condominium": "Condominium", "service residence": "Service Residence",
    "apartment": "Apartment", "studio": "Studio",
    "flat": "Flat", "组屋": "Flat", "duplex": "Duplex",
    "townhouse": "Townhouse Condo",
}

# clear non-rental keywords so food/weather/buy-sell questions stay out_of_scope
OUT_OF_SCOPE_WORDS = [
    "nasi lemak", "makan", "restaurant", "weather", "天气", "prime minister",
    "buy a", "buy condo", "buy house", "for sale", "sell my", "买房", "买排屋", "出售",
]

# Chinese digits, so 三个厕所 can be read as 3 toilets
CHINESE_DIGITS = {"一": "1", "两": "2", "二": "2", "三": "3", "四": "4", "五": "5"}

# room and bathroom counts: 1 or 2 digits, not part of a price such as rm800
BEDROOM_PATTERN = re.compile(r"(?<![\drm])(?<!rm )(\d{1,2})\s*(?:bedrooms?|rooms?|bilik(?!\s*(?:air|mandi))|房|间房)")
BATHROOM_PATTERN = re.compile(r"(?<![\drm])(?<!rm )(\d{1,2})\s*(?:bathrooms?|bilik air|bilik mandi|tandas|toilets?|washrooms?"
                              r"|个?\s*(?:浴室|厕所|卫生间|洗手间))")

# words removed from a property name to get its short name, for example
# "EkoCheras Service Apartment" -> "ekocheras"
NAME_ENDINGS = re.compile(r"\b(service apartments?|serviced apartments?|apartments?|condominiums?|condos?"
                          r"|residences?|residency|suites?|flats?|pangsapuri|kondominium)\b")

# ---------- price words ----------
# support "1.2k" / "1k" write
K_PRICE_PATTERN = re.compile(r"(?:rm\s*)?(\d+(?:\.\d+)?)\s*k\b")

# common university landmarks and Malaysian area abbreviations -> standard areas in the property listing
AREA_ALIASES = {
    "tarumt": "setapak", "tar umt": "setapak", "taruc": "setapak", "tarc": "setapak",
    "sunway uni": "bandar sunway", "sunway university": "bandar sunway",
    "sunway": "bandar sunway", "monash": "bandar sunway", "taylors": "bandar sunway",
    "taylor": "bandar sunway",
    "apu": "bukit jalil", "imu": "bukit jalil",
    "mmu": "cyberjaya", "limkokwing": "cyberjaya",
    "um": "pantai", "universiti malaya": "pantai",
    "ucsi": "cheras", "utar": "kajang", "upm": "seri kembangan",
    "uitm": "shah alam", "nottingham": "semenyih",
    "pj": "petaling jaya", "sj": "subang jaya", "okr": "old klang road",
    "bj": "bukit jalil", "wm": "wangsa maju", "mk": "mont kiara",
    "sk": "seri kembangan",
    "mid valley": "mid valley city", "subang": "subang jaya", "usj": "subang jaya",
    "cyber": "cyberjaya", "kd": "kota damansara", "dpc": "desa parkcity",
    "bkt jalil": "bukit jalil", "bkt bintang": "bukit bintang",
    "ttdi": "taman tun dr ismail", "kl eco": "kl eco city",
}

# common popular apartment aliases -> accurate prop_name in mudah_apartment_cleaned.csv
PROPERTY_ALIASES = {
    "pv13": "Platinum Lake PV 13", "pv 13": "Platinum Lake PV 13",
    "pv15": "Platinum Lake PV 15", "pv 15": "Platinum Lake PV 15",
    "pv20": "Platinum Lake PV 20", "pv 20": "Platinum Lake PV 20",
    "pv21": "Platinum Lake PV 21", "pv 21": "Platinum Lake PV 21",
    "pv12": "Platinum Lake PV 12", "pv 12": "Platinum Lake PV 12",
    "pv10": "PV 10 Platinum Lake Condominium", "pv 10": "PV 10 Platinum Lake Condominium",
}

# A price is "rm" + number (after normalisation, 令吉/马币/块/ringgit are turned into rm).
# With a word such as "under" or "budget" the "rm" can be left out, for example "under 800".
# the number must not be a distance or size, such as "within 500m" or "800 sqft"
NUM = r"(?:rm\s*)?(\d{3,5})(?!\d)(?!\s*(?:m|km|meter|metre|minit|minutes?|mins?|sqft|sq|kaki)\b)(?!\s*米)"
RINGGIT_PATTERN = re.compile(r"(\d{3,5})\s*(?:令吉|马币|块钱|块|ringgit|rgt)")
PRICE_RANGE = [re.compile(r"(?:between|antara)\s*" + NUM + r"\s*(?:and|dan|to|hingga|sampai)\s*" + NUM),
               re.compile(r"(?:rm\s*)?(\d{3,5})\s*(?:to|until|hingga|sampai|到|至|~|-)\s*(?:rm\s*)?(\d{3,5})")]
PRICE_MAX = [re.compile(r"(?:not more than|no more than|tak lebih|tidak lebih|x lebih|不超过)\s*(?:dari|daripada)?\s*" + NUM),
             re.compile(r"(?:under|below|less than|within|max|maximum|budget|kurang dari|kurang daripada)\s*" + NUM),
             re.compile(r"rm\s*(\d{3,5})\s*(?:以下|以内|and below|or less|below|ke bawah|max)")]
PRICE_AROUND = [re.compile(r"(?:around|about|roughly|approximately|approx|sekitar|lebih kurang|dalam|大概|大约|差不多)\s*" + NUM),
                re.compile(r"rm\s*(\d{3,5})\s*(?:左右|or so|ish)")]
PRICE_MIN = [re.compile(r"(?:above|over|more than|at least|minimum|min|from|atas|lebih dari|lebih daripada"
                        r"|melebihi|超过|至少)\s*" + NUM),
             re.compile(r"rm\s*(\d{3,5})\s*(?:and above|or more|above|plus|ke atas|dan ke atas|以上|起)")]

# words that mean "any area is fine" or "show me everything", so the bot searches all areas
ANY_AREA_WORDS = ["any location", "any locations", "any area", "any areas", "any place", "anywhere",
                  "everywhere", "all area", "all areas", "all location", "all locations", "every area",
                  "all rooms", "all units", "all listings", "cheapest",
                  "mana mana", "semua kawasan", "semua tempat", "semua lokasi", "tak kisah kawasan",
                  "tak kisah mana", "tak kisah tempat", "tak kisah lokasi", "semua bilik", "semua rumah",
                  "semua unit", "termurah", "paling murah",
                  "任何地方", "任何地区", "哪里都", "不限地区", "所有地区", "全部地区", "所有房", "全部房",
                  "最便宜"]

# words asking for the most expensive or the cheapest first. Some are after slang
# normalisation: "mahal" and "贵" become "expensive subjective", so "paling mahal" -> "paling expensive"
SORT_HIGH_WORDS = ["most expensive", "more expensive", "priciest", "highest rent", "highest price",
                   "highest", "expensive one", "expensive ones", "paling expensive", "lebih expensive",
                   "termahal", "最 expensive", "最高"]
SORT_LOW_WORDS = ["cheapest", "cheaper", "lowest rent", "lowest price", "lowest", "termurah",
                  "paling murah", "lebih murah", "最便宜", "最低",
                  "not too expensive", "do not want 太 expensive", "tak nak expensive", "不要太贵"]

# a follow-up question builds on the last search: "what about cheras?", "kalau rm1000?",
# "那cheras呢?". Checked on the normalised text ("macam mana" becomes "how").
FOLLOW_UP_START = re.compile(r"^(?:so |ok |okay )?(?:what about|how about|and|then|also|kalau|"
                             r"how dengan|bagaimana dengan|bagaimana pula|that one|那么|那)(?![a-z0-9])")
FOLLOW_UP_ANYWHERE = re.compile(r"(?<![a-z0-9])pula(?![a-z0-9])|呢\s*$")

LISTING_FORMAT = {
    "en": "- {name} ({area}): RM{rent}/month, {rooms} room(s), {baths} bathroom(s), {furnished}",
    "ms": "- {name} ({area}): RM{rent}/bulan, {rooms} bilik, {baths} bilik air, {furnished}",
    "ch": "- {name}（{area}）：RM{rent}/月，{rooms}房{baths}卫，{furnished}"}

# short words used to say which filters were used, for example "(Cheras, 3+ bathrooms)"
FILTER_WORDS = {
    "en": {"rent": "under RM{}", "min": "above RM{}", "range": "RM{}-RM{}", "all": "all areas",
           "rooms": "{} room(s)", "baths": "{}+ bathroom(s)"},
    "ms": {"rent": "bawah RM{}", "min": "atas RM{}", "range": "RM{}-RM{}", "all": "semua kawasan",
           "rooms": "{} bilik", "baths": "{}+ bilik air"},
    "ch": {"rent": "RM{}以下", "min": "RM{}以上", "range": "RM{}-RM{}", "all": "所有地区",
           "rooms": "{}房", "baths": "{}卫以上"}}

# when no area is given, also say how many matching units each area has
AREA_COUNT_HEADER = {"en": "Matching units by area: {items}",
                     "ms": "Unit yang sepadan mengikut kawasan: {items}",
                     "ch": "各地区符合条件的单位：{items}"}
AREA_COUNT_MORE = {"en": " and {n} more areas", "ms": " dan {n} kawasan lagi", "ch": "，还有{n}个地区"}

FACILITY_HEADER = {"en": "Facilities listed for {name}: {items}",
                   "ms": "Kemudahan yang disenaraikan untuk {name}: {items}",
                   "ch": "{name} 列出的设施：{items}"}

SEARCH_INTENTS = {"property_search", "price_inquiry", "room_only_inquiry",
                  "amenity_inquiry", "location_transport"}

# questions that are NOT a search even if they say "any area" or "cheapest"
NOT_SEARCH_INTENTS = {"deposit_inquiry", "utilities_inquiry", "tenancy_terms", "viewing_request",
                      "negotiation_request", "co_renting_inquiry"}


def find_price(text):
    """Returns (min_rent, max_rent, rent_said) from normalised text.
    Supports '1.2k', '500到800', 'under rm800', 'cheras 1000', etc."""
    text = K_PRICE_PATTERN.sub(lambda m: f"rm{int(round(float(m.group(1)) * 1000))}", text)
    for pattern in PRICE_RANGE:
        found = pattern.search(text)
        if found and int(found.group(2)) > int(found.group(1)):
            return int(found.group(1)), int(found.group(2)), int(found.group(1))
    for pattern in PRICE_MAX[:1]:             # "not more than" before "more than"
        found = pattern.search(text)
        if found:
            return None, int(found.group(1)), int(found.group(1))
    for pattern in PRICE_AROUND:              # about 15% either side, rounded to RM10
        found = pattern.search(text)
        if found:
            rent = int(found.group(1))
            return int(round(rent * 0.85, -1)), int(round(rent * 1.15, -1)), rent
    for pattern in PRICE_MIN:
        found = pattern.search(text)
        if found:
            return int(found.group(1)), None, int(found.group(1))
    for pattern in PRICE_MAX[1:]:
        found = pattern.search(text)
        if found:
            return None, int(found.group(1)), int(found.group(1))
    found = re.search(r"rm\s*(\d+)", text)  # a plain price is the maximum budget
    if found:
        return None, int(found.group(1)), int(found.group(1))
    # Bare number fallback (e.g. "cheras 1000"), ignoring distances/sizes
    bare = re.search(r"(?<![a-z0-9])(\d{3,4})(?!\d)(?!\s*(?:m|km|meter|metre|minit|minutes?|mins?|sqft|sq|kaki|米)\b)", text)
    if bare and 300 <= int(bare.group(1)) <= 9999:
        val = int(bare.group(1))
        return None, val, val
    return None, None, None


def detect_language(message):
    if re.search(r"[一-鿿]", message):      # any Chinese character
        return "ch"
    words = re.findall(r"[a-z]+", message.lower())
    hits = sum(1 for w in words if w in MALAY_WORDS)
    return "ms" if hits >= 1 else "en"


def fit_intent_model(texts, labels, C=50):
    # character n-grams work for Malay, English and Chinese together
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True)
    model = LogisticRegression(C=C, max_iter=3000)
    model.fit(vectorizer.fit_transform(texts), labels)
    return vectorizer, model


class RentalBot:
    def __init__(self, data_dir=DATA_DIR, store=None, slang_store=None, tone_store=None, faq_store=None):
        data_dir = Path(data_dir)
        # where corrections and taught slang are saved: local files unless other stores are given
        self.store = store or LocalStore(data_dir / "corrections.csv")
        self.tone = ToneDetector(store=tone_store, data_dir=data_dir)
        self.faq = FAQStore(store=faq_store, data_dir=data_dir)
        self.slang_store = slang_store or LocalStore(data_dir / "learned_slang.csv",
                                                     columns=SLANG_COLUMNS)
        self.store_error = None       # text of the last problem with saving or loading

        # 1. Load the tables
        listings = pd.read_csv(data_dir / "mudah_apartment_cleaned.csv", encoding="utf-8-sig")
        slang = pd.read_csv(data_dir / "rojak_rental_slang_dict_v2.csv")
        self.intents = pd.read_csv(data_dir / "rental_intent_training_v1.csv")

        # Only listings marked usable, and ignore rents under RM200 (placeholder values)
        self.listings = listings[(listings["search_ready"] == "Yes") &
                                 (listings["monthly_rent_rm"] >= 200)].reset_index(drop=True)
        self.areas = sorted(self.listings["area"].dropna().str.lower().unique(),
                            key=len, reverse=True)
        # one column with both facility lists, so one search covers pool, gym, air-cond, ...
        self.listings["all_facilities"] = (self.listings["facilities"].fillna("") + ", " +
                                           self.listings["additional_facilities"].fillna(""))
        self.property_names = self.make_property_names()
        self.name_pattern = self.word_pattern(self.property_names)
        self.area_pattern = self.word_pattern(self.areas)
        self.area_alias_pattern = self.word_pattern(AREA_ALIASES)
        self.prop_alias_pattern = self.word_pattern(PROPERTY_ALIASES)
        self.furnished_pattern = self.word_pattern(FURNISHED_WORDS)
        self.property_type_pattern = self.word_pattern(PROPERTY_TYPE_WORDS)
        self.oos_pattern = self.word_pattern(OUT_OF_SCOPE_WORDS)
        self.any_area_pattern = self.word_pattern(ANY_AREA_WORDS)
        self.sort_high_pattern = self.word_pattern(SORT_HIGH_WORDS)
        self.sort_low_pattern = self.word_pattern(SORT_LOW_WORDS)

        # 2. Slang normaliser (only entries marked safe_to_auto_replace = Yes)
        rules = slang[slang["safe_to_auto_replace"] == "Yes"].copy()
        rules["term"] = rules["slang_term"].str.lower().str.strip()
        rules["length"] = rules["term"].str.len()
        rules = rules.sort_values("length", ascending=False)

        replacement = {row.term: str(row.normalized_text).lower() for row in rules.itertuples()}
        pieces = []
        for row in rules.itertuples():
            t = re.escape(row.term)
            if row.match_type == "substring":      # used for Chinese words
                pieces.append(t)
            else:                                  # phrase and word_boundary
                pieces.append(r"(?<![a-z0-9])" + t + r"(?![a-z0-9])")
        slang_pattern = re.compile("|".join(pieces))

        @lru_cache(maxsize=None)                   # the same text is only cleaned once
        def normalise(text):
            text = str(text).lower().strip()
            text = slang_pattern.sub(lambda m: " " + replacement[m.group(0).strip()] + " ", text)
            text = re.sub(r"[^\w\s+]", " ", text)  # remove punctuation, keep Chinese letters
            return re.sub(r"\s+", " ", text).strip()

        self.base_normalise = normalise            # the slang dictionary only
        self.slang_terms = set(replacement) | set(" ".join(replacement.values()).split())

        # 2b. Slang that people taught the bot (for example "bwh" -> "bawah")
        try:
            self.learned_slang = self.slang_store.load()
        except Exception as error:
            self.store_error = f"Could not load taught slang: {error}"
            self.learned_slang = pd.DataFrame(columns=SLANG_COLUMNS)
        self.build_normaliser()

        # 3. Corrections saved from earlier sessions, then train
        try:
            self.corrections = self.store.load()
        except Exception as error:    # for example no internet: start without corrections
            self.store_error = f"Could not load saved corrections: {error}"
            self.corrections = pd.DataFrame(columns=["text", "intent"])

        if self.tone.store_error and not self.store_error:
            self.store_error = self.tone.store_error

        if self.faq.store_error and not self.store_error:
            self.store_error = self.faq.store_error
        self.retrain()

    # ---------- learning slang ----------
    def latest_slang(self):
        """The newest meaning for each taught slang word (a later one replaces an earlier one)."""
        rows = self.learned_slang.reindex(columns=SLANG_COLUMNS).fillna("")
        rows = rows.assign(slang=rows["slang"].str.lower().str.strip(),
                           meaning=rows["meaning"].str.lower().str.strip())
        return rows.drop_duplicates("slang", keep="last")

    def build_normaliser(self):
        """normalise() = taught slang first, then the slang dictionary.
        Taught slang goes first, so its meaning is cleaned by the dictionary too:
        "bwh rm800" -> "bawah rm800" -> "under rm800"."""
        base = self.base_normalise
        rows = self.latest_slang()
        rows = rows[(rows["slang"] != "") & (rows["meaning"] != "") & (rows["slang"] != rows["meaning"])]
        taught = dict(zip(rows["slang"], rows["meaning"]))
        pieces = []
        for term in sorted(taught, key=len, reverse=True):
            if term.isascii():                    # whole words only, like the dictionary
                pieces.append(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")
            else:                                 # Chinese has no spaces between words
                pieces.append(re.escape(term))
        pattern = re.compile("|".join(pieces)) if pieces else None

        @lru_cache(maxsize=None)
        def normalise(text):
            text = str(text).lower().strip()
            if pattern:
                text = pattern.sub(lambda m: " " + taught[m.group(0)] + " ", text)
            return base(text)

        self.taught_slang = taught
        self.normalise = normalise
        self._known_words = None                  # the word list changes, work it out again

    def teach_slang(self, slang, meaning, save=True):
        """Teach a slang word or short phrase, for example teach_slang("bwh", "bawah").
        Returns True if it was saved (or save=False). Raises ValueError for bad input."""
        slang = re.sub(r"\s+", " ", str(slang).lower().strip())
        meaning = re.sub(r"\s+", " ", str(meaning).lower().strip())
        if not slang or not meaning:
            raise ValueError("Type both the slang word and what it means.")
        if len(slang) > MAX_SLANG_LENGTH or len(meaning) > 2 * MAX_SLANG_LENGTH:
            raise ValueError(f"Keep the slang under {MAX_SLANG_LENGTH} letters.")
        if slang == meaning:
            raise ValueError("The meaning is the same as the slang word.")
        saved = True
        if save:
            try:
                self.slang_store.append_row({"slang": slang, "meaning": meaning})
                self.store_error = None
            except Exception as error:
                saved = False
                self.store_error = f"Could not save the slang: {error}"
        new_row = pd.DataFrame([{"slang": slang, "meaning": meaning}])
        self.learned_slang = pd.concat([self.learned_slang, new_row], ignore_index=True)
        self.build_normaliser()
        self.retrain()                            # the training questions are cleaned again
        
        return saved

    def preview_slang(self, text, slang, meaning):
        """How a message would be cleaned if `slang` meant `meaning` (nothing is saved)."""
        slang = str(slang).lower().strip()
        if slang.isascii():
            piece = r"(?<![a-z0-9])" + re.escape(slang) + r"(?![a-z0-9])"
        else:
            piece = re.escape(slang)
        changed = re.sub(piece, " " + str(meaning).lower().strip() + " ", str(text).lower())
        return self.normalise(changed)

    def known_words(self):
        """Words the bot already understands: from the training questions, the slang
        dictionary, taught slang, area and property names."""
        if self._known_words is None:
            words = set(self.slang_terms)
            texts = list(self.intents["text"]) + list(self.corrections["text"])
            for text in texts:
                words.update(re.findall(r"[a-z]+", self.normalise(text)))
            for name in list(self.areas) + list(self.property_names):
                words.update(re.findall(r"[a-z]+", name))
            words.update(self.taught_slang)
            self._known_words = words
        return self._known_words

    def unknown_words(self, texts, top=15):
        """Words in these messages that the bot has never seen, most common first.
        They are often new slang or typos, for example "bwh", "umah" or "x"."""
        known = self.known_words()
        counts = Counter()
        for text in texts:
            for word in set(re.findall(r"[a-z]+", self.normalise(text))):
                if word not in known and word not in ("a", "i") and not word.startswith("rm"):
                    counts[word] += 1
        return counts.most_common(top)

    # ---------- learning ----------

    def teach_tone(self, phrase, tone, save=True):
        """Teach a tone word or short phrase (casual, urgent, frustrated)."""
        saved = self.tone.teach(phrase, tone, save=save)
        self.store_error = self.tone.store_error
        return saved
    
    def teach_faq(self, question, answer, save=True):
        """Teach a custom FAQ answer that persists in learned_faq.csv."""
        saved = self.faq.teach(question, answer, save=save)
        self.store_error = self.faq.store_error
        return saved
    
    def latest_corrections(self):
        """The corrections file keeps every correction (the history). If the same message
        was corrected more than once, only the newest intent is used for training, so a
        later correction replaces an earlier one. Messages count as the same when they are
        the same after slang normalisation, for example "brp deposit" and "berapa deposit"."""
        rows = self.corrections[["text", "intent"]].copy()
        rows["same_as"] = rows["text"].apply(self.normalise)
        return rows.drop_duplicates("same_as", keep="last")[["text", "intent"]]

    def retrain(self):
        # trained on the train questions PLUS the human corrections (newest one per message)
        train = self.intents[self.intents["split"] == "train"][["text", "intent"]]
        all_train = pd.concat([train, self.latest_corrections()], ignore_index=True)
        self.vectorizer, self.model = fit_intent_model(
            all_train["text"].apply(self.normalise), all_train["intent"])

    def teach(self, message, correct_intent, save=True):
        """Learn a correction. Returns True if it was saved (or save=False), False if the
        saving failed. The bot still uses the correction for now either way."""
        if correct_intent not in INTENT_LIST:
            raise ValueError(f"Unknown intent. Choose from: {INTENT_LIST}")
        message = str(message).strip()[:MAX_CORRECTION_LENGTH]
        if not message:
            return False
        saved = True
        if save:
            try:
                self.store.append(message, correct_intent)
                self.store_error = None
            except Exception as error:
                saved = False
                self.store_error = f"Could not save the correction: {error}"
        new_row = pd.DataFrame([{"text": message, "intent": correct_intent}])
        self.corrections = pd.concat([self.corrections, new_row], ignore_index=True)
        self.retrain()
        self._known_words = None
        return saved

    # ---------- understanding ----------
    def predict_intent(self, message, min_confidence=0.25):
        x = self.vectorizer.transform([self.normalise(message)])
        probs = self.model.predict_proba(x)[0]
        best = probs.argmax()
        confidence = round(float(probs[best]), 2)
        if probs[best] < min_confidence:
            return "unknown", confidence
        return self.model.classes_[best], confidence

    @staticmethod
    def simple_clean(text):
        # lowercase and remove punctuation, but no slang changes (used for property names)
        text = re.sub(r"[^\w\s+]", " ", str(text).lower())
        return re.sub(r"\s+", " ", text).strip()

    def make_property_names(self):
        """Lowercase name -> real property name. Short names such as 'ekocheras' are added
        too, but only when they belong to one property and are not an area name.
        To avoid matching ordinary words (for example 'first', 'damai', 'union'),
        a name must have 2 or more words, or be one long word of 9+ letters."""
        places = set(self.areas) | set(self.listings["region"].dropna().str.lower())
        common = {"brilliant"}                # a normal English word
        def safe(name):
            words = name.split()
            return (name not in places and name not in common and
                    ((len(words) >= 2 and len(name) >= 8) or (len(words) == 1 and len(name) >= 9)))

        names = {}
        short_count = {}
        for real in self.listings["prop_name"].dropna().unique():
            full = self.simple_clean(real)
            if safe(full):
                names[full] = real
            short = re.sub(r"\s+", " ", NAME_ENDINGS.sub(" ", full)).strip()
            if short != full and safe(short):
                short_count.setdefault(short, set()).add(real)
        for short, reals in short_count.items():
            if len(reals) == 1 and short not in names:
                names[short] = reals.pop()
        return names

    @staticmethod
    def word_pattern(words):
        """One regex that finds any of the words as a whole word, longest first."""
        words = sorted(words, key=len, reverse=True)
        return re.compile("|".join(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])" for w in words))

    @staticmethod
    def find_word(pattern, text):
        found = pattern.search(text)
        return found.group(0) if found else None

    def fuzzy_find_area(self, text):
        """Catch minor typos in area names (e.g. 'setapk' -> 'setapak') using difflib."""
        words = re.findall(r"[a-z]{5,}", text)
        candidates = words + [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        for cand in candidates:
            if cand in self.slang_terms:
                continue
            matches = get_close_matches(cand, self.areas, n=1, cutoff=0.82)
            if matches:
                return matches[0], (cand, matches[0])
        return None, None

    def find_slots(self, message):
        text = self.normalise(message)
        plain = self.simple_clean(message)
        for chinese, digit in CHINESE_DIGITS.items():
            text = text.replace(chinese, digit)
        text = RINGGIT_PATTERN.sub(r"rm\1", text)           # 900令吉 -> rm900

        # 1. Property name: aliases (PV13...) first, then exact property names
        prop_alias = self.find_word(self.prop_alias_pattern, plain) or self.find_word(self.prop_alias_pattern, text)
        name = self.find_word(self.name_pattern, plain) or self.find_word(self.name_pattern, text)
        prop_name = PROPERTY_ALIASES[prop_alias] if prop_alias else (self.property_names[name] if name else None)

        # 2. Area: exact match -> university/shortform alias -> fuzzy typo correction
        area = self.find_word(self.area_pattern, text) or self.find_word(self.area_pattern, plain)
        corrected_area = None
        if not area and not prop_name:
            alias = self.find_word(self.area_alias_pattern, plain) or self.find_word(self.area_alias_pattern, text)
            if alias:
                area = AREA_ALIASES[alias]
            else:
                area, corrected_area = self.fuzzy_find_area(plain)

        # Preserve "1.2k" before punctuation removal strips the dot
        price_text = K_PRICE_PATTERN.sub(lambda m: f"rm{int(round(float(m.group(1)) * 1000))}", str(message).lower())
        price_text = RINGGIT_PATTERN.sub(r"rm\1", self.normalise(price_text))
        min_rent, max_rent, rent = find_price(price_text)

        rooms = BEDROOM_PATTERN.search(text)
        baths = BATHROOM_PATTERN.search(text)
        furnished = self.find_word(self.furnished_pattern, text)
        prop_type = self.find_word(self.property_type_pattern, text)
        return {"property": prop_name,
                "property_type": PROPERTY_TYPE_WORDS[prop_type] if prop_type else None,
                "area": area,
                "corrected_area": corrected_area,
                "any_area": bool(self.find_word(self.any_area_pattern, text)),
                "sort": ("high" if self.find_word(self.sort_high_pattern, text) else
                         "low" if self.find_word(self.sort_low_pattern, text) else None),
                "min_rent": min_rent,
                "max_rent": max_rent,
                "rent": rent,                 # the price the user said (used for the deposit)
                "rooms": int(rooms.group(1)) if rooms else None,
                "min_baths": int(baths.group(1)) if baths else None,
                "furnished": FURNISHED_WORDS[furnished] if furnished else None}

    def find_tags(self, message):
        text = self.normalise(message)
        if "parking not required" in text:          # 不用parking / no need parking
            text = text.replace("parking not required", " ")
        found = []
        for word, tag in FACILITY_WORDS.items():
            whole_word = r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])"
            if re.search(whole_word, text) and tag not in found:
                found.append(tag)
        return found

    # ---------- knowledge base (listings) ----------
    def search_listings(self, area=None, max_rent=None, tags=None, max_rooms=None, top=5,
                        rooms=None, min_baths=None, furnished=None, property_name=None,
                        min_rent=None, sort="low", property_type=None):
        result = self.listings
        if property_name:                     # a named property: ignore the area
            result = result[result["prop_name"] == property_name]
        elif area:
            result = result[result["area"].str.lower() == area]
        if min_rent:
            result = result[result["monthly_rent_rm"] >= min_rent]
        if max_rent:
            result = result[result["monthly_rent_rm"] <= max_rent]
        if rooms:                             # the user asked for a number of rooms
            result = result[result["rooms"] == rooms]
        elif max_rooms and not (min_baths or property_name):
            result = result[result["rooms"] <= max_rooms]   # optional cap for room_only_inquiry
        if min_baths:
            result = result[result["bathroom"] >= min_baths]
        if furnished:
            result = result[result["furnished"] == furnished]
        if property_type:
            result = result[result["property_type"] == property_type]
        for tag in (tags or []):
            result = result[result["all_facilities"].str.contains(tag, regex=False)]
        # the same unit is often posted more than once: show each one only once
        shown = ["prop_name", "area", "monthly_rent_rm", "rooms", "bathroom", "furnished"]
        result = result.sort_values("monthly_rent_rm", ascending=(sort != "high"))
        result = result.drop_duplicates(shown)
        return result.head(top) if top else result      # top=None gives every match

    @staticmethod
    def filter_summary(slots, tags, lang):
        words = FILTER_WORDS[lang]
        parts = []
        if slots["property"]:
            parts.append(slots["property"])
        elif slots["area"]:
            parts.append(slots["area"].title())
        else:
            parts.append(words["all"])
        if slots["min_rent"] and slots["max_rent"]:
            parts.append(words["range"].format(slots["min_rent"], slots["max_rent"]))
        elif slots["min_rent"]:
            parts.append(words["min"].format(slots["min_rent"]))
        elif slots["max_rent"]:
            parts.append(words["rent"].format(slots["max_rent"]))
        if slots["rooms"]:
            parts.append(words["rooms"].format(slots["rooms"]))
        if slots["min_baths"]:
            parts.append(words["baths"].format(slots["min_baths"]))
        if slots.get("property_type"):
            parts.append(slots["property_type"])
        if slots["furnished"]:
            parts.append(slots["furnished"])
        parts.extend(tags)
        return " (" + ", ".join(parts) + ")" if parts else ""

    @staticmethod
    def listing_line(row, lang):
        name = row["prop_name"] if isinstance(row["prop_name"], str) else "Unnamed listing"
        rooms = int(row["rooms"]) if pd.notna(row["rooms"]) else "?"
        baths = int(row["bathroom"]) if pd.notna(row["bathroom"]) else "?"
        return LISTING_FORMAT[lang].format(name=name, area=row["area"],
                                           rent=int(row["monthly_rent_rm"]),
                                           rooms=rooms, baths=baths, furnished=row["furnished"])
    @staticmethod
    def format_listings_table(found):
        """Build structured rows for Streamlit dataframe display (adds type, size, parking)."""
        rows = []
        for _, r in found.iterrows():
            rows.append({
                "Property": r["prop_name"] if isinstance(r["prop_name"], str) else "Unnamed",
                "Area": r["area"],
                "Type": r["property_type"] if pd.notna(r["property_type"]) else "-",
                "Rent (RM)": int(r["monthly_rent_rm"]),
                "Rooms": int(r["rooms"]) if pd.notna(r["rooms"]) else "-",
                "Baths": int(r["bathroom"]) if pd.notna(r["bathroom"]) else "-",
                "Size (sqft)": int(r["size_sqft"]) if pd.notna(r["size_sqft"]) else "-",
                "Parking": int(r["parking"]) if pd.notna(r["parking"]) else "-",
                "Furnished": r["furnished"] if pd.notna(r["furnished"]) else "-",
            })
        return rows
    # ---------- main function: message in, reply out ----------
    def is_follow_up(self, message, slots=None, tags=None):
        text = self.normalise(message)
        if FOLLOW_UP_START.search(text) or FOLLOW_UP_ANYWHERE.search(text):
            return True
        # implicit follow-up: short sentence with new filter (e.g. "要冷气", "budget 1200", "cheras")
        has_new_filter = bool((slots and any(slots.values())) or tags)
        is_short = len(text.split()) <= 5 and len(text) <= 25
        return has_new_filter and is_short

    @staticmethod
    def merge_with_last_search(slots, tags, context):
        """Fill in what the new message did not say from the last search.
        A new area replaces the old property, and a new budget replaces the old budget."""
        old_slots, old_tags = context
        merged = dict(old_slots)
        merged["corrected_area"] = None
        if slots.get("max_rent") or slots.get("min_rent"):
            merged["min_rent"], merged["max_rent"], merged["rent"] = None, None, None
        for key, value in slots.items():
            if value:
                merged[key] = value
        if slots["area"]:
            merged["property"] = None
        if slots["property"]:
            merged["area"] = None
        return merged, list(dict.fromkeys(old_tags + tags))
    def reply(self, message, context=None):
        """context: the "context" value of the previous reply, so a follow-up such as
        "what about cheras?" keeps the budget, rooms, facilities, ... of the last search."""
        lang = detect_language(message)
        tone = self.tone.detect(message)

        faq_answer, faq_conf, _ = self.faq.lookup(message, lang=lang)
        if faq_answer:
            text = (TONE_PREFIX[tone][lang] + faq_answer) if tone != "neutral" else faq_answer
            return {"intent": "custom_faq", "confidence": faq_conf, "language": lang, "tone": tone,
                    "slots": {}, "tags": [], "fallback": False, "follow_up": False,
                    "context": context, "text": text, "listings": []}
        
        intent, confidence = self.predict_intent(message)
        slots = self.find_slots(message)
        tags = self.find_tags(message)

        follow_up = bool(context) and self.is_follow_up(message, slots, tags)
        if follow_up:
            slots, tags = self.merge_with_last_search(slots, tags, context)

        # Rule-based fallback: the model was unsure, but the message names an area,
        # property, budget, rooms, bathrooms, furnishing or facility, so it is most
        # likely a search. Example: "is there any available room in stapak" splits
        # its score between room_only_inquiry, property_search and availability_inquiry.
        fallback = False
        listings_table = []
        if intent == "unknown" and (any(slots.values()) or tags):
            intent, fallback = "property_search", True

        # "any location / mana-mana kawasan / 哪里都可以 / cheapest" asks for a search over all
        # areas, even if the model picked another intent. A confident deposit, contract,
        # viewing, ... answer (0.5 or more) is kept, for example "what is the cheapest deposit".
        if (slots["any_area"] and intent != "property_search"
                and (intent not in NOT_SEARCH_INTENTS or confidence < 0.5)):
            intent, fallback = "property_search", True

        # "most expensive / paling mahal / 最贵" asks for a ranking. Slang normalisation turns
        # "mahal" into "expensive subjective", which looks like a negotiation question, so
        # negotiation_request is replaced here too.
        if (slots["sort"] in ("high", "low") and intent != "property_search"
        and (intent not in NOT_SEARCH_INTENTS - {"negotiation_request"}
             or confidence < 0.5)):
            intent, fallback = "property_search", True


        # example: "is there wifi in setapak" has both an area and a facility, so it is a search
        # clear non-rental keywords (food, weather, buy/sell) -> always out_of_scope
        if self.find_word(self.oos_pattern, self.simple_clean(message)):
            intent, fallback = "out_of_scope", False

        # example: "is there wifi in setapak" has both an area and a facility, so it is a search
        if intent == "utilities_inquiry" and (slots["area"] or slots["property"]) and tags:
            intent, fallback = "property_search", True

        # example: "cheras ada bilik tak? RM600" has an area or budget -> treat as a search
        if (intent == "availability_inquiry"
                and (slots["area"] or slots["property"] or slots["max_rent"] or slots["min_rent"])):
            intent, fallback = "property_search", True

        # a follow-up of a search is a search too, unless it clearly asks something else
        # ("what about the deposit?" stays a deposit question and uses the last budget)
        if (follow_up and intent not in SEARCH_INTENTS
                and (intent not in NOT_SEARCH_INTENTS or confidence < 0.5)):
            intent, fallback = "property_search", True

        # only auto-add Near KTM/LRT when the user actually named an area or property
        if intent == "location_transport" and (slots["area"] or slots["property"]) and "Near KTM/LRT" not in tags:
            tags.append("Near KTM/LRT")

        if intent == "unknown":
            text = REPLIES["unknown"][lang]

        elif intent in SEARCH_INTENTS and (any(slots.values()) or tags):
            matches = self.search_listings(slots["area"], slots["max_rent"], tags,
                                           rooms=slots["rooms"], min_baths=slots["min_baths"],
                                           furnished=slots["furnished"],
                                           property_name=slots["property"],
                                           property_type=slots["property_type"],
                                           min_rent=slots["min_rent"], top=None,
                                           sort=slots["sort"],
                                           max_rooms=2 if intent == "room_only_inquiry" else None)
            all_areas = not (slots["area"] or slots["property"])
            found = matches.drop_duplicates("area").head(5) if all_areas else matches.head(5)

            relaxed_note = None
            if len(found) == 0 and slots["max_rent"]:
                # 智能放宽 1：预算放宽 +20%（向上取整到 RM50）
                stretched = int(((slots["max_rent"] * 1.2) + 49) // 50 * 50)
                matches = self.search_listings(slots["area"], stretched, tags,
                                               rooms=slots["rooms"], min_baths=slots["min_baths"],
                                               furnished=slots["furnished"],
                                               property_name=slots["property"],
                                               property_type=slots["property_type"],
                                               min_rent=slots["min_rent"], top=None,
                                               sort=slots["sort"])
                found = matches.drop_duplicates("area").head(5) if all_areas else matches.head(5)
                if len(found) > 0:
                    relaxed_note = RELAXED_BUDGET[lang].format(old=slots["max_rent"], new=stretched)

            if len(found) == 0 and tags:
                # 智能放宽 2：去掉设施限制，保留地区和预算给最接近的房源
                matches = self.search_listings(slots["area"], slots["max_rent"], None,
                                               rooms=slots["rooms"], min_baths=slots["min_baths"],
                                               furnished=slots["furnished"],
                                               property_name=slots["property"],
                                               property_type=slots["property_type"],
                                               min_rent=slots["min_rent"], top=None,
                                               sort=slots["sort"])
                found = matches.drop_duplicates("area").head(5) if all_areas else matches.head(5)
                if len(found) > 0:
                    relaxed_note = RELAXED_TAGS[lang].format(tags=", ".join(tags))

            if len(found) == 0 and slots["property_type"]:
                # 智能放宽 3：如果指定房型（如 Studio）在该区暂无，放开房型限制给同预算房源
                matches = self.search_listings(slots["area"], slots["max_rent"], tags,
                                               rooms=slots["rooms"], min_baths=slots["min_baths"],
                                               furnished=slots["furnished"],
                                               property_name=slots["property"],
                                               min_rent=slots["min_rent"], top=None,
                                               sort=slots["sort"])
                found = matches.drop_duplicates("area").head(5) if all_areas else matches.head(5)
                if len(found) > 0:
                    relaxed_note = RELAXED_TAGS[lang].format(tags=slots["property_type"])

            if len(found) == 0:
                text = NO_RESULT[lang]
            else:
                lines = [self.listing_line(row, lang) for _, row in found.iterrows()]
                listings_table = self.format_listings_table(found)
                if relaxed_note:
                    text = relaxed_note + "\n" + "\n".join(lines)
                else:
                    first = HEADER_HIGH if slots["sort"] == "high" else HEADER
                    header = first[lang].rstrip(":：") + self.filter_summary(slots, tags, lang)
                    text = header + (":" if lang != "ch" else "：") + "\n" + "\n".join(lines)
                if slots.get("corrected_area"):
                    typed, matched = slots["corrected_area"]
                    text = AUTO_CORRECT_NOTE[lang].format(typed=typed, matched=matched.title()) + "\n" + text
                if all_areas:                 # how many matching units each area has
                    counts = matches["area"].value_counts()
                    items = ", ".join(f"{area} ({n})" for area, n in counts.head(10).items())
                    if len(counts) > 10:
                        items += AREA_COUNT_MORE[lang].format(n=len(counts) - 10)
                    text += "\n\n" + AREA_COUNT_HEADER[lang].format(items=items)
                if slots["property"]:         # also list what that property offers
                    items = sorted({f.strip() for f in found["all_facilities"].str.split(",").sum()
                                    if f.strip()})
                    if items:
                        text += "\n\n" + FACILITY_HEADER[lang].format(name=slots["property"],
                                                                     items=", ".join(items))

        elif intent == "deposit_inquiry":
            rent = slots["rent"] or (context[0].get("rent") or context[0].get("max_rent") if context else None)
            if rent:
                text = REPLIES[intent][lang] + " " + DEPOSIT_ESTIMATE[lang].format(rent=rent, total=rent * 3)
            else:
                text = REPLIES[intent][lang]
        else:
            text = REPLIES[intent][lang]

        if tone != "neutral" and intent != "out_of_scope":
            text = TONE_PREFIX[tone][lang] + text

        # remember this search for a follow-up question; otherwise keep the last one
        searched = intent in SEARCH_INTENTS and (any(slots.values()) or tags)
        new_context = (slots, tags) if searched else context
        return {"intent": intent, "confidence": confidence, "language": lang, "tone": tone,
                "slots": slots, "tags": tags, "fallback": fallback, "follow_up": follow_up,
                "context": new_context, "text": text, "listings": listings_table}


if __name__ == "__main__":
    # quick text chat in the terminal: python chatbot.py
    bot = RentalBot()
    print("Rojak Rental Bot. Type 'quit' to stop.")
    context = None
    while True:
        message = input("You: ").strip()
        if message.lower() in ("quit", "exit", "q"):
            break
        result = bot.reply(message, context)
        context = result["context"]
        print("Bot:", result["text"])
        print("   [intent:", result["intent"], "| confidence:", result["confidence"],
              "| language:", result["language"], "| tone:", result["tone"], "]")