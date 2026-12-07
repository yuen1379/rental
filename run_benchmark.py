"""Phase 3 System Testing & Benchmark Script for BMDS2123 NLP Assignment.

Run from the project root:
    py run_benchmark.py

Outputs:
  1. Ablation Study (Word vs Char_wb, Raw vs Slang Dict, V1 vs V2)
  2. 4-Model Comparison (Logistic Regression, Linear SVM, Multinomial NB, KNN)
  3. Per-Language Breakdown on the held-out Test Set (42 questions)
  4. Real-World KL & Selangor Rojak End-to-End Test Suite (20 messy queries)
"""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from chatbot import RentalBot
from evaluation import CUTOFF, evaluate, per_language, scores

REAL_WORLD_CASES = [
    # (query, expected_check_type, expected_value)
    ("Ada rumah dekat Cheras bawah RM1500 tak?", "area", "cheras"),
    ("Want condo in PJ below 1.2k with air-cond", "max_rent", 1200),
    ("cheras 1000", "max_rent", 1000),
    ("wangsa maju 500到800", "min_rent", 500),
    ("nak cari rumah dkt sunway", "area", "bandar sunway"),
    ("got unit near TARUMT?", "area", "setapak"),
    ("PV13多少钱", "property", "Platinum Lake PV 13"),
    ("setapk under 900", "area", "setapak"),
    ("有靠近LRT的房吗 不要太贵", "intent", "property_search"),
    ("setapak有wifi吗", "intent", "property_search"),
    ("Mont Kiara under RM1100", "has_listings", True),
    ("boleh bring kucing tak?", "intent", "custom_faq"),
    ("可以短租三个月吗", "intent", "custom_faq"),
    ("kalau cancel contract burn deposit ke?", "intent", "custom_faq"),
    ("有没有女生房 female unit", "intent", "custom_faq"),
    ("租金RM1200，2+1押金大概多少？", "text_contains", "3600"),
    ("bro cari rumah murah dekat Cheras lah", "tone", "casual"),
    ("urgent nak masuk esok dekat Setapak!!", "tone", "urgent"),
    ("Setapak太贵了 没钱啊???", "tone", "frustrated"),
    ("今天吉隆坡天气怎么样", "intent", "out_of_scope"),
]


def run_ablation(bot):
    intents = bot.intents
    tr = intents[intents["split"] == "train"]
    va = intents[intents["split"] == "validation"]
    te = intents[intents["split"] == "test"]
    y_tr, y_va, y_te = tr["intent"], va["intent"], te["intent"]

    x_tr_raw, x_va_raw, x_te_raw = tr["text"].str.lower(), va["text"].str.lower(), te["text"].str.lower()
    x_tr_norm, x_va_norm, x_te_norm = tr["text"].map(bot.normalise), va["text"].map(bot.normalise), te["text"].map(bot.normalise)

    specs = [
        ("1. Word (1-2) Raw", TfidfVectorizer(analyzer="word", ngram_range=(1, 2)), x_tr_raw, x_va_raw, x_te_raw, 0.30),
        ("2. Word (1-2) + Slang Dict", TfidfVectorizer(analyzer="word", ngram_range=(1, 2)), x_tr_norm, x_va_norm, x_te_norm, 0.30),
        ("3. Char_wb (1-4) Raw", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4)), x_tr_raw, x_va_raw, x_te_raw, 0.30),
        ("4. Char_wb (1-4) + Slang (V1)", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4)), x_tr_norm, x_va_norm, x_te_norm, 0.30),
        ("5. + sublinear_tf & cut=0.25 (V2)", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True), x_tr_norm, x_va_norm, x_te_norm, CUTOFF),
    ]

    rows = []
    for name, vec, xtr, xva, xte, cut in specs:
        clf = LogisticRegression(C=50, max_iter=3000).fit(vec.fit_transform(xtr), y_tr)

        def pred(X):
            probs = clf.predict_proba(vec.transform(X))
            return [clf.classes_[i] if c >= cut else "unknown" for i, c in zip(probs.argmax(1), probs.max(1))]

        va_s = scores(y_va, pred(xva))
        te_s = scores(y_te, pred(xte))
        unk = sum(p == "unknown" for p in pred(xte))
        rows.append({
            "Configuration": name,
            "Val Acc": va_s["Accuracy"],
            "Val F1": va_s["Macro F1"],
            "Test Acc": te_s["Accuracy"],
            "Test F1": te_s["Macro F1"],
            "Unknowns": f"{unk}/42",
        })
    return pd.DataFrame(rows)


def run_real_world_suite(bot):
    rows = []
    passed = 0
    for query, check_type, expected in REAL_WORLD_CASES:
        res = bot.reply(query)
        if check_type in ("area", "max_rent", "min_rent", "property"):
            actual = res["slots"].get(check_type)
            ok = actual == expected
        elif check_type == "intent":
            actual = res["intent"]
            ok = actual == expected
        elif check_type == "tone":
            actual = res.get("tone")
            ok = actual == expected
        elif check_type == "has_listings":
            actual = len(res.get("listings", [])) > 0 or ("- " in res["text"])
            ok = actual == expected
        elif check_type == "text_contains":
            actual = str(expected) in res["text"]
            ok = actual
        else:
            actual, ok = None, False
        passed += int(ok)
        rows.append({"Pass": "PASS" if ok else "FAIL", "Check": f"{check_type}={expected}",
                     "Got": actual, "Query": query})
    return pd.DataFrame(rows), passed, len(REAL_WORLD_CASES)


def main():
    bot = RentalBot()
    print("\n=== 1. ABLATION STUDY (42 Val / 42 Test) ===")
    print(run_ablation(bot).to_string(index=False))

    ev = evaluate(bot.intents, pd.DataFrame(columns=["text", "intent"]), bot.normalise, cutoff=True)
    print("\n=== 2. 4-MODEL COMPARISON (Top Intent, No Cutoff) ===")
    print(ev["comparison"].to_string(index=False))

    test_ho = ev["held_out"][ev["held_out"]["split"] == "test"]
    print(f"\n=== 3. PER-LANGUAGE TEST BREAKDOWN (Cutoff={CUTOFF}) ===")
    print(per_language(test_ho).to_string(index=False))

    rw_df, passed, total = run_real_world_suite(bot)
    print(f"\n=== 4. REAL-WORLD KL & SELANGOR ROJAK SUITE ({passed}/{total} = {passed/total*100:.1f}%) ===")
    print(rw_df.to_string(index=False))


if __name__ == "__main__":
    main()