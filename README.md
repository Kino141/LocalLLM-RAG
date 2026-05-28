# Local AI Chat (Ollama + Internet RAG + Agent)

Class-based local AI web app with:
- Ollama-powered chat + embeddings
- Internet retrieval-augmented generation (query-time web RAG)
- Tool-using agent mode
- Gradio web UI

## Features

- `Plain` mode: normal local LLM chat
- `Web RAG` mode: searches web, fetches pages, chunks + embeds text, retrieves top context, answers with sources
- `Agent` mode: model selects one tool (`web_search` or `web_rag_lookup`) and answers from tool output
- Custom agent builder (save personas with prompts/tools) and agent selector on chat page
- Modular architecture with separated classes/services and commented methods

## Project structure

- `app.py` - Gradio entrypoint and dependency wiring
- `src/local_ai_chat/config.py` - configuration dataclass
- `src/local_ai_chat/ollama_client.py` - chat + embedding client
- `src/local_ai_chat/web_search.py` - search service
- `src/local_ai_chat/web_ingest.py` - web content fetch/cleanup
- `src/local_ai_chat/rag_store.py` - in-memory vector store
- `src/local_ai_chat/rag_pipeline.py` - end-to-end retrieval pipeline
- `src/local_ai_chat/agent.py` - tool-using agent orchestrator
- `src/local_ai_chat/chat_service.py` - mode-based chat dispatcher
- `src/local_ai_chat/agent_store.py` - JSON persistence for custom agents
- `data/agents.json` - saved agents (created at runtime)

## Prerequisites

1. Install and run Ollama locally: [https://ollama.com](https://ollama.com)
2. Pull a chat model and embedding model:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open: `http://localhost:7860`

## Custom agents

1. Open the **Agent Builder** tab.
2. Enter name, description, system prompt, enabled tools, and preferred mode.
3. Click **Save agent**.
4. On the **Chat** tab, pick your agent from **Custom Agent** and send messages.

Agents are stored in `data/agents.json` and survive restarts.

## Configuration

Edit defaults in `src/local_ai_chat/config.py`:
- Ollama URL and model names
- Number of search results and retrieved chunks
- Chunking settings

## Web RAG tips

- Use **Web RAG** mode (Plain mode does not search the internet).
- Pull an embedding model for best retrieval: `ollama pull nomic-embed-text`
- Select that model in **Embedding Model** on the Chat tab.
- Answers are generated as **summaries** of retrieved web context with a **Sources** section.

## Notes

- Internet retrieval quality depends on target pages allowing scraping.
- If a site blocks fetching, the app falls back to search snippets automatically.
- The current vector store is in-memory for simplicity; it resets when the app restarts.
- You can swap in a persistent DB (Chroma/FAISS/LanceDB) later without changing the overall architecture.

