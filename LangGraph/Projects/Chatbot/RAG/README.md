# PDF Chatbot with Tools and Memory

A LangGraph chatbot that answers questions from an uploaded PDF and calls tools when a question needs something else. Each conversation thread has its own document, and past conversations can be reopened from the sidebar.

## What it does

- Upload a PDF in a conversation and ask questions grounded in that document
- Keep documents separate per thread, so two chats never share a document store
- Call web search, calculator or stock tools when the question is not about the PDF
- Stream responses in the UI and show tool activity while a tool runs
- Restore past conversations after the app restarts

## How it works

1. The Streamlit UI in `main.py` handles the chat, the PDF upload and the thread sidebar.
2. `backend.py` loads the PDF with `PyPDFLoader` and splits it into chunks of 1000 characters with 200 characters of overlap.
3. Chunks are embedded and indexed into a thread-specific in-memory FAISS store. Retrieval returns the top 4 chunks with source metadata and filename.
4. A LangGraph graph routes each turn between the model and a `ToolNode` using `tools_condition`. The model decides whether to search the document, call another tool or answer directly.
5. `SqliteSaver` checkpointing, keyed by thread ID, persists conversation state so threads can be listed and reopened.

## Stack

LangGraph, LangChain, OpenAI `gpt-4o-mini` and `text-embedding-3-small`, FAISS, SQLite, Streamlit and DuckDuckGo search.

## Setup

Install dependencies from the repository root requirements file:

```bash
pip install -r ../../../../requirements.txt
```

Create a `.env` file with your OpenAI key:

```text
OPENAI_API_KEY=your_key_here
```

Then run the app from this folder:

```bash
streamlit run main.py
```

## Limitations

- FAISS indexes live in process memory. Chat history persists in SQLite, but uploaded documents are lost when the server restarts and need to be uploaded again.
- One PDF per thread effectively replaces the previous document store for that thread.
- No evals or tests yet. Answer quality has been checked by hand, not measured.
