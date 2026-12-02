from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

@tool
def get_refund_window(customer_tier: str) -> str:
    """Look up the refund window in days for a customer tier."""
    return {"standard": "30 days", "enterprise": "45 days"}.get(
        customer_tier.lower(), "30 days")

llm_with_tools = llm.bind_tools([get_refund_window])
ai_msg = llm_with_tools.invoke(
    "Use the tool: what is the refund window for an enterprise customer?")
print("TOOL CALLS:", ai_msg.tool_calls)   # the request, not the answer

for call in ai_msg.tool_calls:
    result = get_refund_window.invoke(call["args"])
    print("TOOL RESULT:", result)
    tool_msg = ToolMessage(content=str(result), tool_call_id=call["id"])
    print("TOOL MESSAGE:", tool_msg)
    final = llm_with_tools.invoke([
        HumanMessage(content="What is the refund window for enterprise?"),
        ai_msg, tool_msg])
    print("FINAL:", final.content)