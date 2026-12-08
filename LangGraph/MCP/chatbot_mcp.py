"""
MCP learning step 3: LangGraph chatbot powered by remote MCP tools.

This is the final step of the MCP progression:
1. chatbot.py introduced a local Python calculator tool and LangGraph routing.
2. chatbot_async.py converted the same graph into an async implementation.
3. chatbot_mcp.py replaces hand-written local tools with tools discovered from
   an MCP server over HTTP.

The MCP client:
- connects to a remote FastMCP server,
- downloads that server's available tool definitions,
- binds those tools to the chat model,
- and lets ToolNode execute them through the MCP protocol.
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
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

llm = ChatOpenAI(model="gpt-5")

# MCP client configuration: each key is a logical server name.
client = MultiServerMCPClient(
    {
        "expense": {
            # Streamable HTTP connects to the remote MCP server endpoint.
            "transport": "streamable_http",
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
        }
    }
)

class ChatState(TypedDict):
    # New messages are appended so tool calls and tool responses stay ordered.
    messages: Annotated[list[BaseMessage], add_messages]

async def build_graph():
    # MCP discovery happens here; tools are fetched dynamically from the server.
    tools = await client.get_tools()

    # Bind remote MCP tools exactly as local LangChain tools are bound.
    llm_with_tools = llm.bind_tools(tools)

    async def chat_node(state: ChatState):
        # The model decides whether to answer directly or call an MCP tool.
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {'messages': [response]}

    # ToolNode sends tool_calls to the matching MCP adapter and records replies.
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
    chatbot = await  build_graph()

    # Ask the model a question that should trigger one of the remote expense tools.
    result = await chatbot.ainvoke({"messages": [HumanMessage(content="Give all my expenses.")]})

    print(result['messages'][-1].content)

if __name__ == "__main__":
    asyncio.run(main())