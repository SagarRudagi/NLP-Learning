"""Smallest LangChain example in this folder.

It takes a user question, sends it to an OpenAI chat model, and prints the
final plain-text response after parsing.
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Prompt template with one variable: `question`.
prompt = PromptTemplate.from_template("{question}")

# Chat model that generates the answer.
model = ChatOpenAI(model="gpt-4o-mini")
# Parser converts model output object to a plain string.
parser = StrOutputParser()

# End-to-end runnable pipeline: prompt formatting -> LLM call -> string output.
chain = prompt | model | parser

# Example invocation payload for the prompt variable.
result = chain.invoke({"question": "What is the full form of LLM?"})
print(result)
