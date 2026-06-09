"""Shared dataclasses used across modules."""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class SearchResult:
    """A web search result record."""

    title: str
    url: str
    snippet: str


@dataclass
class WebDocument:
    """Fetched and cleaned web page content."""

    url: str
    title: str
    content: str


@dataclass
class CustomAgentProfile:
    """User-defined agent with its own instructions and tools."""

    id: str
    name: str
    description: str
    system_prompt: str
    allowed_tools: List[str] = field(default_factory=lambda: ["web_search", "web_rag_lookup"])
    preferred_mode: str = "Web RAG"


@dataclass
class RagChunk:
    """Chunk of indexed text with provenance."""

    id: str
    source_url: str
    title: str
    text: str
    embedding: List[float] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)

