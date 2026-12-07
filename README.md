# Rental Rojak Chatbot

BMDS2123 Natural Language Processing assignment (Option 4: Rojak / mixed language chatbot).

A property and room rental helper for Kuala Lumpur and Selangor. It understands English, Malay,
Chinese and mixed "rojak" messages, and answers from a rental listings table and prepared replies.

## How it works

0. **Voice (optional)**: press 🎤 in the chat box. Whisper (`faster-whisper`, model "base") turns the
   recording into text. It only chooses English, Malay or Chinese (Indonesian counts as Malay),
   and a short rojak rental prompt nudges it towards words like "bilik", "RM900" and "Setapak".
   The text then goes through the same steps below. The model downloads once (~140 MB, about
   30 seconds) the first time someone uses voice.
1. **Language check**: Chinese characters, or a list of Malay words, decide the reply language.
2. **Slang normalisation**: a rojak slang dictionary turns "brp deposit utk 2br dkt LRT?" into
   "berapa deposit untuk 2 bedrooms dekat lrt". Text is lowercased and punctuation is removed.
   **New slang can be taught** on the Review page (for example bwh → bawah). Taught slang is
   applied first and then the dictionary, so "bwh rm800" becomes "bawah rm800" and then
   "under rm800". The page also lists words in logged messages that the bot has never seen,
   which are often new slang or typos. Taught slang is kept in `data/learned_slang.csv`
   (or on the `app-data` branch); a later meaning for the same word replaces the earlier one.
3. **Intent classifier**: TF-IDF character n-grams with Logistic Regression, 14 intents.
   If the confidence is under 0.30 the bot says it is not sure.
4. **Slots**: a property name, area, price (under, above, between or around a value, for example "bawah RM700", "RM500 to RM800", "1000块左右"), number of rooms and bathrooms, furnishing and facility words (pool, gym, parking, air-cond, ...) are pulled from the message, after slang normalisation. If the model is unsure (below 0.30) but the message has any of these details, a rule treats it as a listing search. Words such as "any location", "mana-mana kawasan" or "哪里都可以" search all areas; without an area the bot shows the cheapest unit in 5 different areas and how many matching units each area has.
5. **Answer**: the listings table is searched, or a reply template is used (English, Malay, Chinese). Results are cheapest first, or most expensive first for "most expensive", "paling mahal" or "最贵". A follow-up such as "what about cheras?", "kalau RM1000?" or "那Kepong呢?" keeps the details of the last search and changes only what the new message says.
6. **Learning from humans**: the "Teach the bot" box in the sidebar saves a corrected intent
   and retrains the model straight away. Corrections are kept in `data/corrections.csv`, or in
   your GitHub repository (see "Saving corrections" below).
7. **Finding what to teach**: unsure messages (intent "unknown", or a rule chose the intent) are
   saved automatically, and testers rate every reply with 👍 or 👎. The **Review** page lists
   only the unsure and 👎 messages, so you label a short list instead of hunting for mistakes
   (active learning). It also shows the 👍 / 👎 counts and lets you download the whole log.
   The log is `data/message_log.csv` (or the same path on the `app-data` branch in GitHub).
   The bot does not teach itself from its own answers: a person always chooses the intent.

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit chat page for everyone: chat box with 🎤, 👍 / 👎 under each reply |
| `pages/Statistics.py` | Statistics page: accuracy, precision, recall, F1, per intent and language, confusion matrix, learning over time, other models |
| `evaluation.py` | Works out the numbers for the Statistics page |
| `pages/Review.py` | Team page (password): review list, teach the last answer, teach slang, settings, rating counts |
| `shared.py` | Secrets, the bot and the message log, shared by both pages |
| `message_log.py` | Saves unsure messages and ratings, builds the review list |
| `chatbot.py` | The chatbot logic (`RentalBot`) |
| `speech.py` | Speech to text with Whisper |
| `replies.py` | Reply templates in three languages (edit the wording here) |
| `storage.py` | Where corrections and the log are saved: a local file or a file in GitHub |
| `tests/` | Tests for saving and for the message log (use a fake GitHub, never your real repo) |
| `.streamlit/secrets.toml.example` | Example of the secrets the app can use |
| `data/mudah_apartment_cleaned.csv` | Cleaned rental listings |
| `data/rojak_rental_slang_dict_v2.csv` | Slang dictionary |
| `data/rental_intent_training_v1.csv` | Intent questions: 308 train (196 first set + 112 added later, `source = assistant_synthetic_v2`), 42 validation, 42 test |
| `notebooks/NLP_assignment_optimised.ipynb` | Notebook with the data cleaning and experiments |
| `tone.py` | Tone of voice detection and online learning (`neutral`, `casual`, `urgent`, `frustrated`) |
| `faq.py` | Built-in trilingual rental FAQs + teachable custom Q&A knowledge base |
| `run_benchmark.py` | Ablation study, 4-model comparison and 20-query KL & Selangor Rojak test suite |

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Text-only terminal version: `python chatbot.py`

Tests: `python -m unittest discover tests`

## Saving corrections

By default corrections go to `data/corrections.csv` on the computer running the app. That is fine
on a laptop. On Streamlit Community Cloud the disk is wiped when the app restarts, so the app can
save the file in your GitHub repository instead (on its own branch, `app-data`, so the main
branch does not change and the app is not restarted by every correction).

1. GitHub: profile picture > Settings > Developer settings > Personal access tokens >
   Fine-grained tokens > Generate new token.
2. Repository access: **Only select repositories**, choose this repo.
   Permissions > Repository permissions > **Contents: Read and write**.
   Set an expiry date after your demo. Copy the token (starts with `github_pat_`).
3. Streamlit Cloud: open the app > Settings > Secrets, and paste the text from
   `.streamlit/secrets.toml.example` with your token. Running locally: save the same text as
   `.streamlit/secrets.toml` (git ignores this file, so the token is never uploaded).
4. The sidebar shows where corrections are being saved. Set `teach_password` so strangers who
   find the app link cannot teach it or open the review list. The same token also saves the
   message log, so nothing else needs setting up.

Never put the token in a file that is committed to GitHub.

## Not done yet

teachable answers, and the rest of the
testing routine (online dataset test, tutor test script). The 👍 / 👎 counts on the Review page
can be used for the classmate test.
