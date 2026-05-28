"""Pipeline that performs search, ingest, index, and retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .models import RagChunk, SearchResult, WebDocument
from .rag_store import InMemoryRagStore
from .web_ingest import WebIngestService
from .web_search import WebSearchService


@dataclass
class RagGatherResult:
    """Outcome of one web RAG retrieval pass."""

    chunks: List[RagChunk]
    search_results: List[SearchResult]
    chunks_added: int
    pages_fetched: int
    used_snippet_fallback: bool


class WebRagPipeline:
    """Builds query-time internet context and retrieves relevant chunks."""

    def __init__(
        self,
        search_service: WebSearchService,
        ingest_service: WebIngestService,
        rag_store: InMemoryRagStore,
    ) -> None:
        self.search_service = search_service
        self.ingest_service = ingest_service
        self.rag_store = rag_store

    def gather_context(self, query: str, top_k: int) -> RagGatherResult:
        """
        Collect context for a query from web search + local vector retrieval.

        Returns:
            RagGatherResult with chunks, search hits, and diagnostic counts.
        """
        search_results = self.search_service.search(query)
        if not search_results:
            return RagGatherResult([], [], 0, 0, False)

        docs = self.ingest_service.fetch_documents(search_results)
        used_snippet_fallback = False
        if not docs:
            docs = self._documents_from_snippets(search_results)
            used_snippet_fallback = bool(docs)

        chunks_added = self.rag_store.add_documents(docs)
        retrieved = self.rag_store.search(query, top_k=top_k)
        return RagGatherResult(
            chunks=retrieved,
            search_results=search_results,
            chunks_added=chunks_added,
            pages_fetched=len(docs),
            used_snippet_fallback=used_snippet_fallback,
        )

    @staticmethod
    def _documents_from_snippets(results: List[SearchResult]) -> List[WebDocument]:
        """Build minimal documents from search snippets only."""
        docs: List[WebDocument] = []
        for result in results:
            snippet = (result.snippet or "").strip()
            if snippet and result.url:
                docs.append(
                    WebDocument(url=result.url, title=result.title, content=snippet)
                )
        return docs

