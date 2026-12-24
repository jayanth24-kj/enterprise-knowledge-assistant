# Enterprise Knowledge Assistant

An agentic Retrieval-Augmented Generation (RAG) platform for enterprise
document intelligence, grounded question answering, and structured extraction.

## Technology Stack

- Python 3.12
- FastAPI
- LangChain
- LangGraph
- MCP
- ChromaDB
- Sentence Transformers
- Azure OpenAI
- Docker
- Pytest

## Planned Capabilities

- PDF, TXT, and Markdown ingestion
- Semantic document chunking and embeddings
- Persistent vector storage
- Stateful agentic retrieval workflows
- Source-grounded answers with page citations
- Relevance filtering and abstention
- Extractive fallback
- REST API and MCP tools
- Automated testing and containerized deployment

## Project Status

Initial project foundation established.
Implementation is in progress.

## Local Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure the required settings.

Never commit `.env` or API credentials.
