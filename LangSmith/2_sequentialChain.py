"""Two-step content pipeline with LangChain.

Step 1 generates a detailed report for a topic.
Step 2 summarizes that generated report into five key points.
"""

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Optional: set a custom LangSmith project name directly in code.
# import os
# os.environ["LANGCHAIN_PROJECT"] = "langsmith-project"


load_dotenv()

# Prompt for long-form generation.
prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

# Prompt for summarizing generated long text.
prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

# First model focuses on rich draft generation.
model1 = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# Second model refines output into concise summary bullets.
model2 = ChatOpenAI(model="gpt-4o", temperature=0.5)


parser = StrOutputParser()

# The output from model1 is parsed to text, injected into prompt2 as {text},
# then model2 produces the final summarized answer.
chain = prompt1 | model1 | parser | prompt2 | model2 | parser

config = {
    'run_name': 'sequential_chain_run', # Custom run name in LangSmith for easier trace search.
    'tags': ['llm app', 'report generation', 'summarization'],
    'metadata': {'model1': 'gpt-4o-mini', 'model1_temp': 0.7, 'model2': 'gpt-4o', 'model2_temp': 0.5, 'parser': 'StrOutputParser'}
}

# Input only needs `topic`; the chain handles all intermediate passing.
result = chain.invoke({'topic': 'Unemployment in India'}, config=config)

print(result)
