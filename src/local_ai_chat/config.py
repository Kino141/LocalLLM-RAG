"""Application configuration models."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class AppConfig:
    """Configuration for local AI chat runtime."""

    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "llama3.1:8b"
    embedding_model: str = "nomic-embed-text"  # required for best Web RAG; snippets still work without it
    search_results_limit: int = 5
    max_web_chars: int = 6000
    max_rag_chunks: int = 5
    chunk_size: int = 700
    chunk_overlap: int = 100
    system_prompt: str = (
        "You are a helpful AI assistant. Use provided context when relevant. "
        "Cite source URLs when you used external content."
    )
    allowed_tools: List[str] = field(
        default_factory=lambda: ["web_search", "web_rag_lookup"]
    )

