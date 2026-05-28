"""High-level chat service that powers UI modes."""

from __future__ import annotations

from typing import List, Optional, Tuple

from .agent import AgentService
from .config import AppConfig
from .models import CustomAgentProfile
from .ollama_client import OllamaClient
from .rag_pipeline import RagGatherResult, WebRagPipeline

RAG_SUMMARY_PROMPT = (
    "You are a research assistant. Summarize the retrieved web context below to answer "
    "the user's question. Rules:\n"
    "- Use only facts supported by the context.\n"
    "- Write a clear, structured summary (short paragraphs or bullets).\n"
    "- End with a **Sources** section listing the URLs you used.\n"
    "- If context is weak or missing, say so honestly."
)


class ChatService:
    """Coordinates plain chat, RAG chat, and agent mode."""

    def __init__(
        self,
        config: AppConfig,
        ollama_client: OllamaClient,
        rag_pipeline: WebRagPipeline,
        agent_service: AgentService,
    ) -> None:
        self.config = config
        self.ollama_client = ollama_client
        self.rag_pipeline = rag_pipeline
        self.agent_service = agent_service

    def ask(
        self,
        mode: str,
        user_message: str,
        history: List[Tuple[str, str]],
        agent: Optional[CustomAgentProfile] = None,
    ) -> str:
        """Dispatch request to selected mode implementation."""
        if mode == "Agent":
            return self.agent_service.run(user_message, history, agent=agent)
        if mode == "Web RAG":
            return self._ask_with_web_rag(user_message, history, agent=agent)
        return self._ask_plain(user_message, history, agent=agent)

    def _system_prompt(self, agent: Optional[CustomAgentProfile]) -> str:
        """Resolve active system prompt for the selected custom agent."""
        if agent and agent.system_prompt.strip():
            return agent.system_prompt.strip()
        return self.config.system_prompt

    def set_models(self, chat_model: str, embedding_model: str) -> None:
        """Apply user-selected models for current and future requests."""
        self.ollama_client.set_models(chat_model=chat_model, embedding_model=embedding_model)

    def _ask_plain(
        self,
        user_message: str,
        history: List[Tuple[str, str]],
        agent: Optional[CustomAgentProfile] = None,
    ) -> str:
        """Standard LLM chat with no external retrieval."""
        messages = [{"role": "system", "content": self._system_prompt(agent)}]
        for human, assistant in history[-8:]:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "assistant", "content": assistant})
        messages.append({"role": "user", "content": user_message})
        return self.ollama_client.chat(messages)

    def _ask_with_web_rag(
        self,
        user_message: str,
        history: List[Tuple[str, str]],
        agent: Optional[CustomAgentProfile] = None,
    ) -> str:
        """Query-time internet RAG flow with explicit summarization."""
        rag_result = self.rag_pipeline.gather_context(
            user_message, top_k=self.config.max_rag_chunks
        )

        if not rag_result.search_results:
            return (
                "I could not retrieve web results for that query. "
                "Check your internet connection, confirm **Web RAG** mode is selected, "
                "and try again."
            )

        if not rag_result.chunks:
            return self._summarize_search_snippets_only(user_message, rag_result, agent)

        context = self._format_context(rag_result.chunks)
        retrieval_note = (
            f"Sources indexed: {rag_result.pages_fetched} page(s), "
            f"{rag_result.chunks_added} chunk(s)."
        )
        if rag_result.used_snippet_fallback:
            retrieval_note += " (Used search snippets because some pages could not be fetched.)"

        system = f"{self._system_prompt(agent)}\n\n{RAG_SUMMARY_PROMPT}"
        messages = [{"role": "system", "content": system}]
        for human, assistant in history[-6:]:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "assistant", "content": assistant})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"{retrieval_note}\n\n"
                    f"## Retrieved context\n{context}\n\n"
                    f"## Question\n{user_message}\n\n"
                    "Provide a summarized answer based on the context above."
                ),
            }
        )
        return self.ollama_client.chat(messages)

    def _summarize_search_snippets_only(
        self,
        user_message: str,
        rag_result: RagGatherResult,
        agent: Optional[CustomAgentProfile] = None,
    ) -> str:
        """Summarize from search snippets when chunk retrieval returns nothing."""
        lines = []
        for i, hit in enumerate(rag_result.search_results, start=1):
            lines.append(
                f"[{i}] {hit.title}\nURL: {hit.url}\nSnippet: {hit.snippet}"
            )
        context = "\n\n".join(lines)
        system = f"{self._system_prompt(agent)}\n\n{RAG_SUMMARY_PROMPT}"
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    "Only search snippets were available (pages could not be fully indexed).\n\n"
                    f"{context}\n\n"
                    f"Question: {user_message}\n\n"
                    "Summarize what the snippets say and list source URLs."
                ),
            },
        ]
        return self.ollama_client.chat(messages)

    @staticmethod
    def _format_context(chunks) -> str:
        """Format RAG chunks into prompt-ready text."""
        if not chunks:
            return "No context available."
        entries = []
        for i, chunk in enumerate(chunks, start=1):
            entries.append(
                f"[{i}] URL: {chunk.source_url}\n"
                f"Title: {chunk.title}\n"
                f"Text: {chunk.text[:700]}"
            )
        return "\n\n".join(entries)

