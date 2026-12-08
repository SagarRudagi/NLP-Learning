"""
MCP learning step 2: asynchronous LangGraph tool chatbot.

This builds on chatbot.py by keeping the same calculator tool and graph flow,
but switches model calls and graph execution to async APIs. This step prepares
the code for MCP clients, whose network-based tool discovery and execution are
best handled asynchronously.

Execution flow:
1. build_graph() creates the async LangGraph state machine.
2. main() starts one event loop with asyncio.run().
3. ainvoke() runs the graph without blocking the calling thread.
4. The chat node uses ainvoke(), while ToolNode executes calculator calls.
"""

from langgraph.graph import StateGraph, START
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
import asyncio

load_dotenv()

llm = ChatOpenAI(model="gpt-5")

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform add, subtraction, multiplication, or division."""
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
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}

tools = [calculator]

llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    # Reducer appends messages rather than replacing earlier conversation turns.
    messages: Annotated[list[BaseMessage], add_messages]

def build_graph():

    async def chat_node(state: ChatState):
        # The async model call lets MCP-ready callers avoid blocking I/O.
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {'messages': [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    chatbot = graph.compile()
    return chatbot

async def main():
    chatbot = build_graph()

    # Ainvoke keeps the complete graph execution asynchronous.
    result = await chatbot.ainvoke({"messages": [HumanMessage(content="Find the modulus of 132354 and 23 and give answer like a cricket commentator.")]})

    print(result['messages'][-1].content)

if __name__ == "__main__":
    asyncio.run(main())