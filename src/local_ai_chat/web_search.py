"""Web search service using the ``ddgs`` package."""

from __future__ import annotations

from typing import List

from ddgs import DDGS

from .models import SearchResult


class WebSearchService:
    """Search the public web for a user query."""

    def __init__(self, result_limit: int = 5) -> None:
        self.result_limit = result_limit

    def search(self, query: str) -> List[SearchResult]:
        """
        Run a web search query and normalize results.

        Args:
            query: User query.

        Returns:
            List of search results.
        """
        results: List[SearchResult] = []
        raw: list = []
        try:
            with DDGS() as client:
                raw = list(client.text(query, max_results=self.result_limit) or [])
        except Exception:
            raw = []

        for item in raw:
            if not isinstance(item, dict):
                continue
            url = item.get("href") or item.get("link") or item.get("url") or ""
            snippet = item.get("body") or item.get("snippet") or item.get("description") or ""
            title = item.get("title") or "Untitled"
            if url:
                results.append(SearchResult(title=title, url=url, snippet=snippet))
        return results
