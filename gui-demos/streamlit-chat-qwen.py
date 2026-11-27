"""Chat with hosted Qwen, preserving history and showing a thinking indicator.

Set HUGGINGFACEHUB_API_TOKEN in .env, then run:
uv run streamlit run gui-demos/streamlit-chat-qwen.py
"""

import os

from dotenv import find_dotenv, load_dotenv
from huggingface_hub import InferenceClient
import streamlit as st


# 1. Load credentials. Inference runs on Hugging Face, so no local model is needed.
load_dotenv(find_dotenv())
TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
MODEL = "Qwen/Qwen2.5-72B-Instruct"
SYSTEM_MESSAGE = """You are a relationship expert who listens carefully before
providing advice. Ask thoughtful, open-ended questions to understand the user's
situation. Be empathetic and patient, helping them reflect on their feelings
and experiences and arrive at their own conclusions."""


def generate_response(history):
    """Send the system instructions followed by the conversation in order."""
    client = InferenceClient(api_key=TOKEN)
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_MESSAGE}, *history],
        max_tokens=500,
    )
    return completion.choices[0].message.content


# 2. Session state keeps messages between Streamlit's top-to-bottom reruns.
st.set_page_config(page_title="Relationship Chatbot", page_icon="♥️")
st.title("Relationship Chatbot")
if not TOKEN:
    st.info("Set HUGGINGFACEHUB_API_TOKEN in .env to start chatting.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if st.sidebar.button("Reset Chat"):
    st.session_state.messages = []

# 3. Render previous turns before accepting the next message.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Show the new message, request a reply, then save the completed turn.
if prompt := st.chat_input("Talk to me"):
    if prompt.strip():
        user_message = {"role": "user", "content": prompt}
        with st.chat_message("user"):
            st.markdown(prompt)
        history = [*st.session_state.messages, user_message]
        try:
            with st.spinner("Thinking..."):
                response = generate_response(history)
        except Exception as error:
            st.error(f"Could not get a reply: {error}")
        else:
            with st.chat_message("assistant"):
                st.markdown(response)
            st.session_state.messages = [
                *history, {"role": "assistant", "content": response}
            ]
