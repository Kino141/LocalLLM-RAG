"""Fetch and clean webpage content for indexing."""

from __future__ import annotations

import re
from typing import List

import requests
from bs4 import BeautifulSoup

from .models import SearchResult, WebDocument


class WebIngestService:
    """Download and sanitize webpage text for RAG."""

    def __init__(self, max_chars: int = 6000) -> None:
        self.max_chars = max_chars

    def fetch_documents(self, results: List[SearchResult]) -> List[WebDocument]:
        """
        Fetch pages from search results and return parsed documents.

        Falls back to search snippets when a page cannot be downloaded or parsed.
        """
        docs: List[WebDocument] = []
        for result in results:
            doc = self._fetch_with_fallback(result)
            if doc and doc.content.strip():
                docs.append(doc)
        return docs

    def _fetch_with_fallback(self, result: SearchResult) -> WebDocument | None:
        """Try full page fetch; use search snippet if fetch fails or is too short."""
        try:
            doc = self._fetch_single(result.url)
            if len(doc.content.strip()) >= 120:
                return doc
        except Exception:
            pass

        snippet = (result.snippet or "").strip()
        if snippet:
            return WebDocument(
                url=result.url,
                title=result.title,
                content=snippet[: self.max_chars],
            )
        return None

    def _fetch_single(self, url: str) -> WebDocument:
        """Fetch and parse a single URL."""
        response = requests.get(
            url,
            timeout=20,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                )
            },
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "lxml")

        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.extract()

        title = (soup.title.string or "").strip() if soup.title else url
        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()
        text = text[: self.max_chars]

        return WebDocument(url=url, title=title, content=text)

