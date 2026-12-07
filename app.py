"""Streamlit page for the KL & Selangor Rojak rental chatbot.

Run with:  streamlit run app.py
This page is for everyone: chat, quick prompts, active filters and structured listing tables.
Teaching, the review list, slang, tone and settings are on pages/Review.py in the sidebar.
"""
import streamlit as st

from message_log import new_id
from shared import load_bot, load_log, read_question
from speech import LANGUAGES

st.set_page_config(page_title="Rojak Rental Bot", page_icon="🏠",
                   initial_sidebar_state="collapsed")
st.title("🏠 Rojak Rental Bot (KL & Selangor)")
st.caption("Property & room rental helper for Kuala Lumpur and Selangor. "
           "Ask in English, Malay, Chinese or Rojak — by typing or with 🎤.")

bot = load_bot()
log = load_log()

if "messages" not in st.session_state:
    st.session_state.messages = []      # list of {"role", "content", "info", "listings", ...}

QUICK_PROMPTS = [
    "Ada rumah dekat Cheras bawah RM1500 tak?",
    "Want condo in PJ below 1.2k with air-cond",
    "租金RM1200，2+1押金大概多少？",
    "bro urgent nak cari rumah dekat Sunway!!",
]


def save_rating(index):
    """Called when a thumbs button is clicked under reply number `index`."""
    message = st.session_state.messages[index]
    value = st.session_state[f"rating_{message['id']}"]     # 1 = thumbs up, 0 = down
    if value is None:
        return
    event = "thumbs_up" if value == 1 else "thumbs_down"
    log.add(event, message["id"], message["question"], message["result"])


def active_filter_badges(context):
    """Build readable filter chips from the remembered search context."""
    if not context:
        return []
    slots, tags = context
    badges = []
    if slots.get("property"):
        badges.append(f"🏢 {slots['property']}")
    elif slots.get("area"):
        badges.append(f"📍 {slots['area'].title()}")
    if slots.get("min_rent") and slots.get("max_rent"):
        badges.append(f"💰 RM{slots['min_rent']}-RM{slots['max_rent']}")
    elif slots.get("max_rent"):
        badges.append(f"💰 ≤RM{slots['max_rent']}")
    elif slots.get("min_rent"):
        badges.append(f"💰 ≥RM{slots['min_rent']}")
    if slots.get("rooms"):
        badges.append(f"🛏️ {slots['rooms']} rooms")
    if slots.get("min_baths"):
        badges.append(f"🚿 {slots['min_baths']}+ baths")
    if slots.get("property_type"):
        badges.append(f"🏘️ {slots['property_type']}")
    if slots.get("furnished"):
        badges.append(f"🛋️ {slots['furnished']}")
    if slots.get("furnished"):
        badges.append(f"🛋️ {slots['furnished']}")
    for tag in tags:
        badges.append(f"✨ {tag}")
    return badges


def strip_bullet_lines(text):
    """Keep header/notes when listings are already shown in a structured table."""
    lines = [line for line in text.splitlines() if not line.startswith("- ")]
    return "\n".join(lines).strip()


def handle_question(question, voice=None):
    """Run the bot on a question and append both user and assistant turns."""
    result = bot.reply(question, st.session_state.get("last_search"))
    st.session_state.last_search = result["context"]
    info = (f"intent: {result['intent']} | confidence: {result['confidence']} "
            f"| language: {result['language']} | tone: {result['tone']}")
    if result.get("follow_up"):
        info += " | follow-up: kept the details of the last search"
    if result.get("fallback"):
        info += " | chosen by rule: listing details found"
    reply_id = new_id()
    log.add_if_unsure(reply_id, question, result)

    user_message = {"role": "user", "content": question}
    if voice:
        user_message["content"] = "🎤 " + question
        user_message["info"] = (f"voice to text: {LANGUAGES[voice['language']]} "
                                f"({voice['probability']}) in {voice['seconds']}s")
    st.session_state.messages.append(user_message)
    st.session_state.messages.append(
        {"role": "assistant", "content": result["text"], "info": info, "id": reply_id,
         "question": question, "listings": result.get("listings", []),
         "result": {k: result[k] for k in ("intent", "confidence", "language", "fallback")}})


# ---------- Active filters bar + New Search button ----------
badges = active_filter_badges(st.session_state.get("last_search"))
if badges:
    f_col, btn_col = st.columns([4, 1])
    f_col.markdown("**Active filters:** " + " ".join(f"`{b}`" for b in badges))
    if btn_col.button("🔄 New search", use_container_width=True):
        st.session_state.last_search = None
        st.rerun()

# ---------- Welcome quick prompts (shown before first message) ----------
clicked_prompt = None
if not st.session_state.messages:
    st.markdown("**Try asking (click to test):**")
    cols = st.columns(2)
    for i, prompt in enumerate(QUICK_PROMPTS):
        if cols[i % 2].button(prompt, key=f"quick_{i}", use_container_width=True):
            clicked_prompt = prompt

# ---------- Chat input (text or voice) ----------
typed_question, voice = read_question(
    st.chat_input("Type your question, or press 🎤 to speak", accept_audio=True))
question = clicked_prompt or typed_question
if question:
    handle_question(question, voice if not clicked_prompt else None)
    if clicked_prompt:
        st.rerun()

# ---------- Conversation history ----------
show_details = st.session_state.get("show_details", True)
for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("listings"):
            st.markdown(strip_bullet_lines(message["content"]))
            st.dataframe(message["listings"], hide_index=True, use_container_width=True)
        else:
            st.markdown(message["content"])
        if show_details and message.get("info"):
            st.caption(message["info"])
        if message.get("id"):
            st.feedback("thumbs", key=f"rating_{message['id']}",
                        on_change=save_rating, args=(index,))