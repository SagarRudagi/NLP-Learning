"""
MCP learning step 1: basic LangGraph tool chatbot.

This is the starting implementation. It defines a normal Python calculator
tool, binds that tool to an OpenAI chat model, and uses a small LangGraph
state machine to route between the model and ToolNode.

Execution flow:
1. The graph sends chat messages to the calculator/chat model.
2. If the model requests a tool, LangGraph routes to the tools node.
3. ToolNode executes the calculator and adds the result to message state.
4. The model receives that result and creates the final response.
"""

from langgraph.graph import StateGraph, START
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool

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

# Binding exposes each tool's name and input schema to the model.
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    # add_messages combines new chat/tool messages with existing conversation state.
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    # Send the complete visible chat history to the model.
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {'messages': [response]}

# ToolNode is LangGraph's built-in executor for model-requested tool calls.
tool_node = ToolNode(tools)

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile()

# A single user message starts the graph.
result = chatbot.invoke({"messages": [HumanMessage(content="Find the modulus of 132354 and 23 and give answer like a cricket commentator.")]})

print(result['messages'][-1].content)