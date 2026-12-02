from langchain_core.messages import HumanMessage
import streamlit as st
from langgraphBackend import chatbot

# The thread ID identifies the LangGraph conversation. Reusing it preserves
# the same state across messages, while changing it starts a new thread.
CONFIG = {'configurable': {'thread_id': "thread_1" }}

# Streamlit reruns the script after each interaction, so use session state to
# preserve chat history between those reruns.
if 'messages_history' not in st.session_state:
    st.session_state['messages_history'] = []

# Recreate the previous chat messages in the UI before accepting new input.
for message in st.session_state['messages_history']:
    with st.chat_message(message["role"]):
        st.text(message["content"]) 

# chat_input returns None until the user submits a message.
user_input = st.chat_input("Type your message here...")

if user_input:
    # Add the submitted text to history and display it immediately as a user
    # message.
    st.session_state['messages_history'].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    # Stream the model response instead of waiting for the full answer. Each
    # event contains a message chunk and metadata; only the chunk text is shown.
    # write_stream returns the complete text after all chunks have been written.
    with st.chat_message("assistant"):
        ai_message = st.write_stream(message_chunk.content for message_chunk, metadata in chatbot.stream({"messages": [HumanMessage(content=user_input)]}, config=CONFIG, stream_mode="messages"))

    # Save the fully assembled assistant response so it can be restored and
    # displayed on future Streamlit reruns.
    st.session_state['messages_history'].append({"role": "assistant", "content": ai_message})
