"""
Author's note:
This Streamlit app is a chat UI for the LangGraph backend. It supports
multi-thread conversations, restores prior thread history from checkpoints, and
streams assistant responses while showing tool-usage status when tools run.
"""

import streamlit as st
from backend import chatbot, get_all_thread_ids
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid

def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    # Start a fresh thread and clear only the in-memory UI transcript.
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id):
    # Pull persisted LangGraph state for a given thread.
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    # If the thread has no messages yet, return an empty list.
    return state.values.get("messages", [])

# Initialize session-scoped UI state.
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_thread_ids()

add_thread(st.session_state["thread_id"])

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        # Convert LangChain messages to Streamlit-friendly role/content dicts.
        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages

# Re-render chat transcript after every Streamlit rerun.
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # Optimistically render/store user input before backend streaming starts.
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    # Thread-aware config keeps each conversation isolated in checkpoint storage.
    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        # Mutable holder lets the stream generator create/update one status box.
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # Show tool activity only when a ToolMessage appears.
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Yield only assistant text chunks into write_stream.
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        # Mark status complete only when at least one tool was invoked.
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    # Persist assistant reply in UI history so it survives reruns.
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )