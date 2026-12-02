from langchain_core.messages import HumanMessage
import streamlit as st
from langgraphBackend import chatbot

# The thread ID tells LangGraph to use the same conversation state for every
# request made through this UI. Messages with a new thread ID would start a
# separate conversation.
CONFIG = {'configurable': {'thread_id': "thread_1" }}

# Streamlit reruns this script after each interaction. Session state preserves
# the chat history across reruns, so initialize it only when it does not exist.
if 'messages_history' not in st.session_state:
    st.session_state['messages_history'] = []

# Rebuild the visible chat UI from the saved history on every rerun.
for message in st.session_state['messages_history']:
    with st.chat_message(message["role"]):
        st.text(message["content"]) 

# chat_input renders a text box and returns a value only after the user submits
# a message. When the app is idle, user_input is None.
user_input = st.chat_input("Type your message here...")

if user_input:
    # Save and immediately display the user's message so it stays in the
    # conversation while LangGraph generates a response.
    st.session_state['messages_history'].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)
    
    # Wrap the submitted text as a LangChain message and send it to the chatbot
    # graph. The CONFIG thread ID lets the graph retain conversational context.
    response = chatbot.invoke({"messages": [HumanMessage(content=user_input)]}, config=CONFIG)

    # The graph may return multiple messages, so use the final message as the
    # assistant's current response.
    ai_message = response["messages"][-1].content

    # Persist the assistant response along with the user message. This allows
    # both turns to be reconstructed on the next Streamlit rerun.
    st.session_state['messages_history'].append({"role": "assistant", "content": ai_message})

    # Render the assistant's response in the chat after invocation completes.
    with st.chat_message("assistant"):
        st.text(ai_message)

