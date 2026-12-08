"""
Author's Note: This Streamlit chatbot can keep and switch between multiple
conversation threads using LangGraph's in-memory checkpointer. A thread's
history can be accessed anytime while the application process is running.
However, the history is stored in RAM and is lost when the page is refreshed,
the app restarts or the server process stops. This example does not store
conversations in a database; a database-backed checkpointer is needed for
permanent chat history.
"""


from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
from backend import chatbot, get_all_thread_ids
import uuid
import os

os.environ["LANGCHAIN_PROJECT"] = "LangGraph RAG Chatbot"


# Utility functions

# Create a unique thread ID for every new conversation.
def generate_thread_id():
    return uuid.uuid4()

# Clear the visible chat and create a new LangGraph thread. add_thread records
# the new thread ID in Streamlit session state so it appears in the sidebar.
def reset_chat():
    st.session_state['messages_history'] = []
    st.session_state['thread_id'] = generate_thread_id()
    add_thread(st.session_state['thread_id'])

# Keep each thread ID only once in the conversation list.
def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id) 

# Retrieve the complete checkpointed message list for a selected thread.
def load_conversation(thread_id):
    return chatbot.get_state(config={'configurable': {'thread_id': thread_id }}).values['messages']



# Streamlit reruns the script after each interaction, so use session state to
# preserve chat history between reruns within the current browser session.
if 'messages_history' not in st.session_state:
    st.session_state['messages_history'] = []

# Initialize a thread immediately so the first message belongs to a known
# conversation.
if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

# Track all conversation IDs created in this Streamlit session.
if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = get_all_thread_ids()

# Ensure the active thread is available in the sidebar.
add_thread(st.session_state['thread_id'])

# Sidebar UI
st.sidebar.title("LangGraphChatbot")

# Starting a new chat resets the visible history and switches to a fresh
# LangGraph thread.
if st.sidebar.button("New Chat"):
    reset_chat()

# Show the newest conversations first by reversing the stored thread list.
st.sidebar.header("My Conversations")
for thread_id in st.session_state['chat_threads'][::-1]:
    # Selecting a thread changes the active ID and reloads its checkpointed
    # messages from the in-memory checkpointer.
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []

        # Convert LangChain message objects into the simple dictionary format
        # used by this Streamlit chat UI.
        for message in messages:
            if isinstance(message, HumanMessage):
                temp_messages.append({"role": "user", "content": message.content})
            else:
                temp_messages.append({"role": "assistant", "content": message.content})
        st.session_state['messages_history'] = temp_messages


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


    # The thread ID identifies the LangGraph conversation. Reusing it preserves
    # the same state across messages, while changing it starts a new thread.
    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id'] },
              'metadata': { # This captures the thread information in LangSmith. The current version automatically captures this without specifying it manually.
                  'thread_id': st.session_state['thread_id']
              },
              'run_name': "Chat Run" }

    # Stream the model response instead of waiting for the full answer. Each
    # event contains a message chunk and metadata; only the chunk text is shown.
    # write_stream returns the complete text after all chunks have been written.
    with st.chat_message("assistant"):
        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]}, config=CONFIG, stream_mode="messages"):
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    # Save the fully assembled assistant response so it can be restored and
    # displayed on future Streamlit reruns.
    st.session_state['messages_history'].append({"role": "assistant", "content": ai_message})



