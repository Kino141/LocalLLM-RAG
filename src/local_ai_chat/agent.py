"""Simple tool-using agent orchestrator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .config import AppConfig
from .models import CustomAgentProfile
from .ollama_client import OllamaClient
from .rag_pipeline import WebRagPipeline
from .web_search import WebSearchService


@dataclass
class ToolResult:
    """Represents a tool execution outcome."""

    name: str
    output: str


class AgentService:
    """
    Minimal multi-tool agent.

    The agent asks the model for the best tool action, executes the selected tool,
    then asks the model to produce a final answer using tool output.
    """

    def __init__(
        self,
        config: AppConfig,
        ollama_client: OllamaClient,
        web_search_service: WebSearchService,
        web_rag_pipeline: WebRagPipeline,
    ) -> None:
        self.config = config
        self.ollama_client = ollama_client
        self.web_search_service = web_search_service
        self.web_rag_pipeline = web_rag_pipeline
        self.tools: Dict[str, Callable[[str], ToolResult]] = {
            "web_search": self._tool_web_search,
            "web_rag_lookup": self._tool_web_rag_lookup,
        }

    def run(
        self,
        user_query: str,
        chat_history: List[Tuple[str, str]],
        agent: Optional[CustomAgentProfile] = None,
    ) -> str:
        """Run one agent cycle with one planned tool call."""
        allowed_tools = self._allowed_tools(agent)
        action = self._plan_action(user_query, chat_history, allowed_tools)
        tool_name = action.get("tool")
        tool_input = action.get("input", user_query)

        if tool_name not in self._active_tools(agent):
            return self._answer_without_tools(user_query, chat_history, agent)

        tool_result = self._active_tools(agent)[tool_name](tool_input)
        return self._finalize_answer(user_query, chat_history, tool_result, agent)

    def _system_prompt(self, agent: Optional[CustomAgentProfile]) -> str:
        """Resolve system prompt from custom agent or app defaults."""
        if agent and agent.system_prompt.strip():
            return agent.system_prompt.strip()
        return self.config.system_prompt

    def _allowed_tools(self, agent: Optional[CustomAgentProfile]) -> List[str]:
        """Resolve allowed tool names for planning."""
        if agent and agent.allowed_tools:
            tools = [tool for tool in agent.allowed_tools if tool in self.tools]
            if tools:
                return tools
        return list(self.config.allowed_tools)

    def _active_tools(self, agent: Optional[CustomAgentProfile]) -> Dict[str, Callable[[str], ToolResult]]:
        """Return tool callables enabled for the active agent."""
        names = set(self._allowed_tools(agent))
        return {name: fn for name, fn in self.tools.items() if name in names}

    def _plan_action(
        self,
        user_query: str,
        chat_history: List[Tuple[str, str]],
        allowed_tools: List[str],
    ) -> Dict[str, str]:
        """Ask model to choose one tool action in strict JSON."""
        prompt = (
            "Select exactly one tool for this query. Allowed tools: "
            f"{', '.join(allowed_tools)}. "
            "Return ONLY JSON with keys: tool, input. "
            "If no tool is needed, set tool to 'none'.\n"
            f"User query: {user_query}\n"
            f"Recent history: {chat_history[-3:]}"
        )
        raw = self.ollama_client.chat(
            [
                {"role": "system", "content": "You are a tool planner that emits strict JSON only."},
                {"role": "user", "content": prompt},
            ]
        )
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return {"tool": data.get("tool", "none"), "input": data.get("input", user_query)}
        except json.JSONDecodeError:
            pass
        return {"tool": "none", "input": user_query}

    def _tool_web_search(self, query: str) -> ToolResult:
        """Tool that returns concise search snippets."""
        results = self.web_search_service.search(query)
        lines = [
            f"- {r.title}\n  URL: {r.url}\n  Snippet: {r.snippet}"
            for r in results[: self.config.search_results_limit]
        ]
        return ToolResult(name="web_search", output="\n".join(lines) or "No results found.")

    def _tool_web_rag_lookup(self, query: str) -> ToolResult:
        """Tool that performs web retrieval and returns top chunks with sources."""
        result = self.web_rag_pipeline.gather_context(query, top_k=self.config.max_rag_chunks)
        chunks = result.chunks
        if not chunks:
            return ToolResult(name="web_rag_lookup", output="No RAG context found.")
        lines = []
        for chunk in chunks:
            lines.append(
                f"- Source: {chunk.source_url}\n"
                f"  Title: {chunk.title}\n"
                f"  Chunk: {chunk.text[:500]}..."
            )
        return ToolResult(name="web_rag_lookup", output="\n".join(lines))

    def _answer_without_tools(
        self,
        user_query: str,
        chat_history: List[Tuple[str, str]],
        agent: Optional[CustomAgentProfile] = None,
    ) -> str:
        """Fallback standard chat response when no tool is selected."""
        messages = [{"role": "system", "content": self._system_prompt(agent)}]
        for human, assistant in chat_history[-6:]:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "assistant", "content": assistant})
        messages.append({"role": "user", "content": user_query})
        return self.ollama_client.chat(messages)

    def _finalize_answer(
        self,
        user_query: str,
        chat_history: List[Tuple[str, str]],
        tool_result: ToolResult,
        agent: Optional[CustomAgentProfile] = None,
    ) -> str:
        """Build final response grounded in selected tool output."""
        messages = [{"role": "system", "content": self._system_prompt(agent)}]
        for human, assistant in chat_history[-6:]:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "assistant", "content": assistant})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"User query: {user_query}\n\n"
                    f"Tool used: {tool_result.name}\n"
                    f"Tool output:\n{tool_result.output}\n\n"
                    "Answer clearly and cite URLs from tool output where relevant."
                ),
            }
        )
        return self.ollama_client.chat(messages)

