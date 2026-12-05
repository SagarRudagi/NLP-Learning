"""Tool-using ReAct agent demo.

The agent can decide between a search tool and a weather API tool, then reason
step-by-step to answer user queries that need external information.
"""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_classic.agents import create_react_agent, AgentExecutor
from langsmith import Client
from dotenv import load_dotenv

load_dotenv()
client = Client()

# Search tool for general web lookups.
search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city: str) -> str:
  """
  Fetch current weather data for a given city via weatherstack API.
  """
  # API returns JSON with temperature and location details.
  url = f'https://api.weatherstack.com/current?access_key=f07d9636974c4120025fadf60678771b&query={city}'

  response = requests.get(url)

  return response.json()

# LLM powers ReAct "Thought -> Action -> Observation -> Answer" loop.
llm = ChatOpenAI(model="gpt-4o-mini")

# Step 2: Pull the ReAct prompt from LangChain Hub
prompt = client.pull_prompt("hwchase17/react", dangerously_pull_public_prompt=True)  # pulls the standard ReAct agent prompt

# Step 3: Create the ReAct agent manually with the pulled prompt
agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)

# # Step 4: Wrap with executor that runs the reasoning loop and tool calls.
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True,
    max_iterations=5
)

# What is the release date of Dhadak 2?
# What is the current temp of gurgaon
# Identify the birthplace city of Kalpana Chawla (search) and give its current temperature.

# Step 5: Ask a question that may require tool usage.
response = agent_executor.invoke({"input": "Who gifted the Statue of Liberty to New York City?"})
print(response)

# `response` includes intermediate details; `output` is the final plain answer.
print(response['output'])