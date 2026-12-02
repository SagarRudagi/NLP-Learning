from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


class State(TypedDict):
    question: str
    tries: int
    answer: str


# --- the linear chain that breaks ---
# chain = prompt | llm | parser      # one fixed path, start to end
# It cannot: branch on the question, retry one failed step, loop back,
# or pause mid-run for a human. Each of those needs a graph.

# --- the graph that can ---
def route(state: State) -> Literal["refund", "shipping"]:
    """BRANCHING: pick a lane from the question."""
    if "refund" in state["question"].lower():
        return "refund"
    return "shipping"


def refund_lookup(state: State) -> dict:
    """A flaky lookup: fails on the first try, works on the second."""
    if state["tries"] == 0:
        print("refund lookup failed, will retry")
        return {"tries": 1}
    return {"tries": 2, "answer": "Refunds are issued within 30 days."}


def shipping_lookup(state: State) -> dict:
    return {"answer": "Shipping is free on orders over $50."}


def should_retry(state: State) -> Literal["retry", "done"]:
    """LOOP-BACK: only the failed step repeats, with a guard."""
    if state["answer"] == "" and state["tries"] < 2:
        return "retry"
    return "done"


def generate(state: State) -> dict:
    return {"answer": state["answer"]}


builder = StateGraph(State)
builder.add_node("refund_lookup", refund_lookup)
builder.add_node("shipping_lookup", shipping_lookup)
builder.add_node("generate", generate)
builder.add_conditional_edges(
    START, route,
    {"refund": "refund_lookup", "shipping": "shipping_lookup"})
builder.add_conditional_edges(
    "refund_lookup", should_retry,
    {"retry": "refund_lookup", "done": "generate"})
builder.add_edge("shipping_lookup", "generate")
builder.add_edge("generate", END)

# PAUSE: stop before "generate" so a human can approve the answer first.
# The checkpointer (Module 3) is what makes resume possible.
graph = builder.compile(
    checkpointer=MemorySaver(), interrupt_before=["generate"])
config = {"configurable": {"thread_id": "demo"}}
result = graph.invoke(
    {"question": "How long do I have to get a refund?",
     "tries": 0, "answer": ""}, config)
print("paused, next node:", graph.get_state(config).next)
print("state so far:", repr(result["answer"]), "| tries:", result["tries"])

# Human approves, then resume from exactly where it stopped:
final = graph.invoke(None, config)
print("after resume:", repr(final["answer"]))
