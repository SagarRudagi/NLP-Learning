# Blog Writing Agent

A LangGraph agent that researches a topic when it needs current sources and writes a technical blog in parallel sections.

Give it a topic. A router decides whether the topic can be written from model knowledge or needs web research first. An orchestrator then plans 5 to 9 sections as a typed schema. Parallel workers write one section each. A reducer orders the finished sections and places up to 3 generated diagrams before writing the final Markdown file.

## How it works

```mermaid
flowchart LR
    Topic --> Router
    Router -->|needs current sources| Research[Tavily research]
    Router -->|evergreen topic| Orchestrator
    Research --> Orchestrator
    Orchestrator --> Workers[Parallel section workers]
    Workers --> Reducer[Reducer subgraph]
    Reducer --> Markdown[Markdown blog]
```

- **Router** picks closed book, hybrid or open book mode with a structured decision. Research only runs when the topic needs it.
- **Research** searches Tavily and extracts deduplicated evidence with citation links. Dates are taken from sources and never guessed.
- **Orchestrator** returns a Pydantic plan of 5 to 9 sections. Each section has a goal, bullets and a word target.
- **Workers** run in parallel through LangGraph `Send`. Each worker writes one section and the sections merge sorted by task id, so the final order is guaranteed.
- **Reducer** orders the sections, plans up to 3 diagrams and generates them with Gemini. If image generation fails, the blog still completes with a fallback block in place of the image.
- **Frontend** is a Streamlit app that streams graph progress with plan, evidence, preview, images and log views. It exports Markdown and ZIP downloads.

## Sample output

Committed drafts in this folder run from 1,870 to 2,695 words with 6 to 8 sections each. The news roundup on AI agents in 2026 carries 32 citation links from its research pass.

## Run it

Install the dependencies:

```bash
pip install langgraph langchain-openai langchain-tavily pydantic python-dotenv google-genai streamlit pandas
```

Create a `.env` file with your keys:

```bash
OPENAI_API_KEY=your_key
TAVILY_API_KEY=your_key
GOOGLE_API_KEY=your_key
```

`GOOGLE_API_KEY` is only needed for diagram generation. Text generation uses `gpt-4.1-mini`.

Start the frontend from this folder:

```bash
streamlit run frontend.py
```

## Project files

- `masterAgentWithImageCapabilities.py` is the complete agent with routing, research, parallel writing and diagram placement.
- `frontend.py` is the Streamlit interface.
- The earlier files show the build in stages, from `vanillaAgent.py` through the research versions to the final agent.

## Limitations

No automated tests or evals yet. Diagram generation is implemented with a graceful fallback but the committed sample blogs do not include generated images yet.
