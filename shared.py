"""Things both pages need: the secrets, the bot and the message log.

st.cache_resource makes one bot and one log for the whole running app, so the chat page
and the review page use the same ones.
"""
import streamlit as st

from chatbot import DATA_DIR, SLANG_COLUMNS, RentalBot
from message_log import LOG_COLUMNS, MessageLog
from storage import COLUMNS, GitHubStore
from tone import TONE_COLUMNS
from faq import FAQ_COLUMNS

def secret(name, default=None):
    # st.secrets raises an error when no secrets are set, so wrap it
    try:
        return st.secrets[name]
    except Exception:
        return default


def make_store(path, columns=COLUMNS):
    """A GitHub store when the [github] secret is set, otherwise None (a local file is used)."""
    github = secret("github")
    if github:
        return GitHubStore(token=github["token"], repo=github["repo"],
                           branch=github.get("branch", "app-data"), path=path, columns=columns)
    return None


@st.cache_resource          # load the data and train the model once, not on every click
def load_bot():
    return RentalBot(store=make_store("data/corrections.csv"),
                     slang_store=make_store("data/learned_slang.csv", SLANG_COLUMNS),
                     tone_store=make_store("data/learned_tone.csv", TONE_COLUMNS),
                     faq_store=make_store("data/learned_faq.csv", FAQ_COLUMNS))


@st.cache_resource
def load_log():
    return MessageLog(store=make_store("data/message_log.csv", LOG_COLUMNS),
                      path=DATA_DIR / "message_log.csv")


@st.cache_resource(show_spinner="Loading the speech model (first time only, about 30 seconds)...")
def load_speech():
    """Whisper speech to text. Returns (model, None), or (None, error text) if it cannot load.
    The model size can be changed with the secret whisper_model = "small" (better, slower)."""
    try:
        from speech import SpeechToText
        return SpeechToText(secret("whisper_model", "base")), None
    except Exception as error:
        return None, f"Voice input is not available: {error}"


def teaching_allowed(key):
    """True if no teach_password is set, or the right password was typed in."""
    teach_password = secret("teach_password")
    if not teach_password or st.session_state.get("teach_ok"):
        return True
    if st.text_input("Teaching password", type="password", key=key) == teach_password:
        st.session_state["teach_ok"] = True       # remembered on both pages for this visit
        return True
    return False


def read_question(value):
    """The chat box gives typed text, a voice recording, or nothing.
    Returns (question text, voice details or None)."""
    if not value:
        return None, None
    if isinstance(value, str):
        return value, None
    if value.text and value.text.strip():
        return value.text.strip(), None
    if value.audio is None:
        return None, None
    speech, error = load_speech()
    if speech is None:
        st.warning(error)
        return None, None
    with st.spinner("Listening..."):
        heard = speech.transcribe(value.audio)   # Whisper picks English, Malay or Chinese
    if not heard["text"]:
        st.warning("I could not hear any words. Please try again, a bit closer to the microphone.")
        return None, None
    return heard["text"], heard
