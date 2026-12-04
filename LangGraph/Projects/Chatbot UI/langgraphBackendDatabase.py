from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3
from dotenv import load_dotenv


# Load API credentials and other environment variables from a local .env file.
load_dotenv()

# The model is created once and reused whenever the graph processes a message.
llm = ChatOpenAI(model="gpt-4o-mini")

# The graph state stores the full conversation. add_messages tells LangGraph to
# append new messages instead of replacing the previous list.
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Each chat request passes the current conversation into this node. The model
# response is returned as a new message for LangGraph to append to the state.
def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False) #Check same thread is False because SqliteSaver may be accessed from multiple threads.

# In-memory checkpoints keep conversation state by thread ID while the process
# is running. Use a persistent checkpointer instead for restarts or deployments.
checkpointer = SqliteSaver(conn=conn)

# Build a minimal graph with one node: input starts at chat_node, and the
# response is sent to END when the node finishes.
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

# Compile the graph into the chatbot object imported by the Streamlit app.
# The checkpointer enables the graph to remember separate conversation threads.
chatbot = graph.compile(checkpointer=checkpointer)

def get_all_thread_ids():
    all_thread_ids = set()
    for checkpoint in checkpointer.list(None):
        all_thread_ids.add(checkpoint.config['configurable']['thread_id'])
    return list(all_thread_ids)