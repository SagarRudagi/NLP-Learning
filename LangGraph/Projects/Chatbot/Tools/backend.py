"""
Author's note:
This module wires a LangGraph chatbot backend that can either respond directly
or call tools (search, calculator, stock quote) before responding. It is
designed for multi-turn chat and uses SQLite checkpointing so each thread can
resume with memory.
"""

from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from dotenv import load_dotenv
import sqlite3
import requests
from ddgs.exceptions import DDGSException

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")

# Web search tool used for general factual lookups.
raw_search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def web_search(query: str) -> dict:
    """
    Search the web for a given query and return text results.
    Returns a structured error instead of raising if search fails.
    """
    try:
        return {"query": query, "result": raw_search_tool.run(query)}
    except DDGSException as exc:
        return {"query": query, "error": f"DuckDuckGo search failed: {exc}"}

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    # Returns raw provider response so UI/LLM can inspect available fields.
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    )
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as exc:
        return {"symbol": symbol, "error": f"Stock API request failed: {exc}"}


tools = [web_search, get_stock_price, calculator]
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    # `add_messages` appends new model/tool messages instead of replacing history.
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)

# SQLite checkpoints persist per-thread conversation state across requests.
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

# Every user turn first goes to the LLM node.
graph.add_edge(START, "chat_node")

# If model emits tool calls -> route to tools node, else flow can end.
graph.add_conditional_edges("chat_node",tools_condition)
# After tool execution, control returns to LLM with updated messages.
graph.add_edge('tools', 'chat_node')

# Compile to a runnable chatbot with persistent checkpointing.
chatbot = graph.compile(checkpointer=checkpointer)

def get_all_thread_ids():
    """Return all stored thread IDs from SQLite checkpoints."""
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)