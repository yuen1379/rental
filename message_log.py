"""Message log: the questions a person should look at, and the thumbs up / down ratings.

Two ways to make teaching faster than finding mistakes by hand:

1. Unsure messages are saved automatically. A message is "unsure" when the model's
   confidence is below 0.25 (intent "unknown") or when a rule had to choose the intent.
   A person then only needs to label this short list (active learning).
2. Testers rate each reply with thumbs up or down. Thumbs down replies also go on the
   list to review, and the counts give a simple "helpful" score for the classmate test.

The log only grows: a review is saved as a new row that points to the message's id,
so two people using the app at the same time never overwrite each other.

Columns
    id             short id of the bot reply
    time           when the row was saved (UTC)
    event          "unsure", "thumbs_up", "thumbs_down", "taught" or "dismissed"
    text           the user's message
    intent         the intent the bot used
    confidence     the model's confidence
    language       en / ms / ch
    rule           "yes" if a rule chose the intent
    correct_intent the intent a person chose when reviewing ("taught" rows only)
"""
import uuid
from datetime import datetime, timezone

import pandas as pd

from storage import LocalStore

LOG_COLUMNS = ["id", "time", "event", "text", "intent", "confidence", "language", "rule",
               "correct_intent"]
TO_REVIEW = {"unsure", "thumbs_down"}       # these events put a message on the review list
DONE = {"taught", "dismissed"}              # these events take it off again
UNSURE_BELOW = 0.30


def new_id():
    return uuid.uuid4().hex[:10]


def is_unsure(result):
    return result["intent"] == "unknown" or bool(result.get("fallback"))


class MessageLog:
    def __init__(self, store=None, path="message_log.csv"):
        self.store = store or LocalStore(path, columns=LOG_COLUMNS)
        self.error = None                   # text of the last problem, shown in the app

    # ---------- saving ----------
    def add(self, event, message_id, text, result=None, correct_intent=""):
        """Save one row. Returns True if it was saved."""
        result = result or {}
        row = {"id": message_id,
               "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
               "event": event,
               "text": str(text)[:300],
               "intent": result.get("intent", ""),
               "confidence": result.get("confidence", ""),
               "language": result.get("language", ""),
               "rule": "yes" if result.get("fallback") else "",
               "correct_intent": correct_intent}
        try:
            self.store.append_row(row)
            self.error = None
            return True
        except Exception as error:          # never let logging break the chat
            self.error = f"Could not save to the message log: {error}"
            return False

    def add_if_unsure(self, message_id, text, result):
        if is_unsure(result):
            return self.add("unsure", message_id, text, result)
        return False

    # ---------- reading ----------
    def load(self):
        try:
            rows = self.store.load()
            self.error = None
        except Exception as error:
            self.error = f"Could not load the message log: {error}"
            rows = pd.DataFrame(columns=LOG_COLUMNS)
        return rows.reindex(columns=LOG_COLUMNS).fillna("")

    @staticmethod
    def pending(rows):
        """Messages that are unsure or rated thumbs down and not reviewed yet, newest first.
        One row per message id."""
        done_ids = set(rows.loc[rows["event"].isin(DONE), "id"])
        # the latest rating wins: a thumbs down later changed to thumbs up is not pending
        ratings = rows[rows["event"].isin({"thumbs_up", "thumbs_down"})].groupby("id").tail(1)
        changed_to_up = set(ratings.loc[ratings["event"] == "thumbs_up", "id"])
        todo = rows[rows["event"].isin(TO_REVIEW) & ~rows["id"].isin(done_ids)]
        todo = todo[~((todo["event"] == "thumbs_down") & todo["id"].isin(changed_to_up))]
        return todo.drop_duplicates("id", keep="last").iloc[::-1]

    @staticmethod
    def summary(rows):
        """Counts for the report: ratings (latest per reply), unsure messages, reviews."""
        ratings = rows[rows["event"].isin({"thumbs_up", "thumbs_down"})].groupby("id").tail(1)
        up = int((ratings["event"] == "thumbs_up").sum())
        down = int((ratings["event"] == "thumbs_down").sum())
        return {"thumbs_up": up,
                "thumbs_down": down,
                "helpful_rate": round(up / (up + down), 2) if up + down else None,
                "unsure": int((rows["event"] == "unsure").sum()),
                "taught": int((rows["event"] == "taught").sum()),
                "dismissed": int((rows["event"] == "dismissed").sum())}
