"""Model evaluation: accuracy, precision, recall and F1 on questions the model never trained on.

Used by the Statistics page (pages/Statistics.py). Everything is worked out from the data,
so the numbers update when the training data or the human corrections change.

Words used here
    validation  42 questions used earlier to choose settings (a bit optimistic)
    test        42 questions kept aside for the final score (the honest number)
    top intent  the model's best guess, always
    cut-off     what the bot really does: below 0.25 confidence it says "unknown"
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from chatbot import fit_intent_model

CUTOFF = 0.25
FIRST_SOURCE = "assistant_synthetic_examples"     # the first 196 training questions


def predict(vectorizer, model, texts, cutoff=True):
    """Intent and confidence for each text (already normalised)."""
    probs = model.predict_proba(vectorizer.transform(texts))
    best = probs.argmax(axis=1)
    intents = [model.classes_[i] for i in best]
    confidence = probs.max(axis=1).round(2)
    if cutoff:
        intents = [i if c >= CUTOFF else "unknown" for i, c in zip(intents, confidence)]
    return intents, confidence


def scores(true, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, predicted, average="macro", zero_division=0, labels=sorted(set(true)))
    return {"Accuracy": round(accuracy_score(true, predicted), 3),
            "Precision": round(precision, 3), "Recall": round(recall, 3),
            "Macro F1": round(f1, 3)}


def leaked(corrections, held_out, normalise):
    """Corrections that are the same as a validation or test question (after cleaning).
    They must be left out of the evaluation, or the score would be too good."""
    held = set(held_out["text"].map(normalise))
    return corrections["text"].map(normalise).isin(held)


def training_stages(intents, corrections, normalise):
    """The training data at each step of the project, to show the bot learning over time."""
    train = intents[intents["split"] == "train"][["text", "intent", "source"]]
    held_out = intents[intents["split"] != "train"]
    clean = corrections[~leaked(corrections, held_out, normalise)][["text", "intent"]]
    return {
        "1. First training set": train[train["source"] == FIRST_SOURCE][["text", "intent"]],
        "2. + added questions": train[["text", "intent"]],
        "3. + human corrections": pd.concat([train[["text", "intent"]], clean], ignore_index=True),
    }


def evaluate(intents, corrections, normalise, cutoff=True):
    """All the numbers for the Statistics page."""
    held_out = intents[intents["split"].isin(["validation", "test"])].copy()
    held_out["clean"] = held_out["text"].map(normalise)
    stages = training_stages(intents, corrections, normalise)

    # 1. the score after each stage
    progress = []
    for stage, train in stages.items():
        vectorizer, model = fit_intent_model(train["text"].map(normalise), train["intent"])
        for split in ("validation", "test"):
            part = held_out[held_out["split"] == split]
            predicted, _ = predict(vectorizer, model, part["clean"], cutoff)
            progress.append({"Training data": stage, "Questions": len(train), "Set": split,
                             **scores(part["intent"], predicted)})

    # 2. details for the current model (the last stage)
    final = list(stages.values())[-1]
    vectorizer, model = fit_intent_model(final["text"].map(normalise), final["intent"])
    held_out["predicted"], held_out["confidence"] = predict(vectorizer, model, held_out["clean"],
                                                            cutoff)
    held_out["correct"] = held_out["predicted"] == held_out["intent"]

    # 3. other models on the same features, for comparison (top intent, no cut-off)
    comparison = []
    features = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True)
    x_train = features.fit_transform(final["text"].map(normalise))
    others = {"Logistic Regression (ours)": model,
              "Linear SVM (LinearSVC)": LinearSVC(C=1.0, dual="auto", random_state=42),
              "K-Nearest Neighbours (k=5, cosine)": KNeighborsClassifier(n_neighbors=5,
                                                                          metric="cosine"),
              "Naive Bayes (multinomial)": MultinomialNB()}
    for name, other in others.items():
        if name.startswith("Logistic"):
            vec, clf = vectorizer, model
        else:
            vec, clf = features, other.fit(x_train, final["intent"])
        for split in ("validation", "test"):
            part = held_out[held_out["split"] == split]
            guess = clf.predict(vec.transform(part["clean"]))
            comparison.append({"Model": name, "Set": split, **scores(part["intent"], guess)})

    return {"progress": pd.DataFrame(progress),
            "held_out": held_out,
            "comparison": pd.DataFrame(comparison),
            "left_out": int(leaked(corrections, intents[intents["split"] != "train"],
                                   normalise).sum()),
            "corrections_used": len(final) - len(stages["2. + added questions"])}


def per_intent(held_out):
    rows = []
    labels = sorted(held_out["intent"].unique())
    precision, recall, f1, support = precision_recall_fscore_support(
        held_out["intent"], held_out["predicted"], labels=labels, zero_division=0)
    for i, label in enumerate(labels):
        rows.append({"Intent": label, "Precision": round(precision[i], 2),
                     "Recall": round(recall[i], 2), "F1": round(f1[i], 2),
                     "Questions": int(support[i])})
    return pd.DataFrame(rows)


def per_language(held_out):
    names = {"en": "English", "ms": "Malay", "zh": "Chinese", "rojak": "Rojak"}
    table = held_out.groupby("language_mix")["correct"].agg(["mean", "sum", "count"]).reset_index()
    return pd.DataFrame({"Language": table["language_mix"].map(names).fillna(table["language_mix"]),
                         "Accuracy": table["mean"].round(2),
                         "Right": table["sum"].astype(int), "Questions": table["count"]})


def confusion(held_out):
    labels = sorted(held_out["intent"].unique())
    if (held_out["predicted"] == "unknown").any():
        labels = labels + ["unknown"]
    matrix = confusion_matrix(held_out["intent"], held_out["predicted"], labels=labels)
    table = pd.DataFrame(matrix, index=labels, columns=labels)
    return table.drop(index="unknown", errors="ignore")
