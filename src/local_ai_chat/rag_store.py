"""In-memory vector store for lightweight local RAG."""

from __future__ import annotations

import math
from typing import List
from uuid import uuid4

from .models import RagChunk, WebDocument
from .ollama_client import OllamaClient


class InMemoryRagStore:
    """Stores embedded chunks and retrieves by cosine similarity."""

    def __init__(self, ollama_client: OllamaClient, chunk_size: int, chunk_overlap: int):
        self.ollama_client = ollama_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunks: List[RagChunk] = []

    def add_documents(self, docs: List[WebDocument]) -> int:
        """Split, embed, and add documents into the in-memory index."""
        total_added = 0
        for doc in docs:
            for chunk_text in self._chunk_text(doc.content):
                emb = self.ollama_client.embed(chunk_text)
                self._chunks.append(
                    RagChunk(
                        id=str(uuid4()),
                        source_url=doc.url,
                        title=doc.title,
                        text=chunk_text,
                        embedding=emb,
                    )
                )
                total_added += 1
        return total_added

    def search(self, query: str, top_k: int) -> List[RagChunk]:
        """Retrieve the top K chunks matching a user query."""
        if not self._chunks:
            return []

        query_emb = self.ollama_client.embed(query)
        if query_emb:
            scored = [
                (self._cosine_similarity(query_emb, chunk.embedding), chunk)
                for chunk in self._chunks
                if chunk.embedding
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            vector_hits = [chunk for score, chunk in scored[:top_k] if score > 0]
            if vector_hits:
                return vector_hits

        return self._keyword_search(query, top_k)

    def _keyword_search(self, query: str, top_k: int) -> List[RagChunk]:
        """Fallback retrieval when embeddings are unavailable."""
        terms = [word.lower() for word in query.split() if len(word) > 2]
        if not terms:
            return self._chunks[-top_k:]

        scored: list[tuple[int, RagChunk]] = []
        for chunk in self._chunks:
            text = chunk.text.lower()
            score = sum(1 for term in terms if term in text)
            if score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored:
            return [chunk for _, chunk in scored[:top_k]]
        return self._chunks[-top_k:]

    def _chunk_text(self, text: str) -> List[str]:
        """Create overlapping character chunks for recall and continuity."""
        if not text:
            return []
        chunks: List[str] = []
        start = 0
        step = max(1, self.chunk_size - self.chunk_overlap)
        while start < len(text):
            end = start + self.chunk_size
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            start += step
        return chunks

    @staticmethod
    def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
        """Compute cosine similarity for two vectors."""
        if not v1 or not v2 or len(v1) != len(v2):
            return -1.0
        dot = sum(a * b for a, b in zip(v1, v2))
        n1 = math.sqrt(sum(a * a for a in v1))
        n2 = math.sqrt(sum(b * b for b in v2))
        if n1 == 0 or n2 == 0:
            return -1.0
        return dot / (n1 * n2)

