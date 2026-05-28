"""Thin Ollama HTTP client for chat and embeddings."""

from __future__ import annotations

from typing import Dict, List

import requests


class OllamaClient:
    """Client wrapper around Ollama's local REST API."""

    def __init__(self, base_url: str, chat_model: str, embedding_model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Send a chat completion request to Ollama.

        Args:
            messages: Conversation entries in role/content format.

        Returns:
            The assistant text response.
        """
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={"model": self.chat_model, "messages": messages, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        return payload.get("message", {}).get("content", "").strip()

    def embed(self, text: str) -> List[float]:
        """
        Generate an embedding vector for text via Ollama.

        Tries the modern ``/api/embed`` endpoint first, then legacy ``/api/embeddings``.

        Args:
            text: Input text to embed.

        Returns:
            Dense vector representation, or empty list if embedding fails.
        """
        text = (text or "").strip()
        if not text:
            return []

        # Modern Ollama (returns {"embeddings": [[...], ...]})
        try:
            response = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.embedding_model, "input": text},
                timeout=120,
            )
            if response.ok:
                payload = response.json()
                embeddings = payload.get("embeddings") or []
                if embeddings and embeddings[0]:
                    return embeddings[0]
        except requests.RequestException:
            pass

        # Legacy Ollama (returns {"embedding": [...]})
        try:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
                timeout=120,
            )
            response.raise_for_status()
            payload = response.json()
            vector = payload.get("embedding", [])
            if vector:
                return vector
        except requests.RequestException:
            pass

        return []

    def list_models(self) -> List[str]:
        """
        List locally available Ollama models.

        Returns:
            Model names available from `ollama list` / `/api/tags`.
        """
        response = requests.get(f"{self.base_url}/api/tags", timeout=30)
        response.raise_for_status()
        payload = response.json()
        models = payload.get("models", [])
        names = [item.get("name", "") for item in models]
        return [name for name in names if name]

    def set_models(self, chat_model: str, embedding_model: str) -> None:
        """Update active chat and embedding model names."""
        self.chat_model = chat_model
        self.embedding_model = embedding_model

