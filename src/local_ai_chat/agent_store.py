"""Persistent storage for user-created agent profiles."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import List, Optional
from uuid import uuid4

from .models import CustomAgentProfile

DEFAULT_TOOLS = ["web_search", "web_rag_lookup"]
VALID_MODES = ("Plain", "Web RAG")
LEGACY_AGENTS_PATH = Path(__file__).resolve().parents[2] / "data" / "agents.json"


def default_agents_path() -> Path:
    """User-local path for saved agents (outside the project directory)."""
    data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return base / "local_ai_chat" / "agents.json"


def migrate_legacy_agents(storage_path: Path) -> None:
    """Move agents from the old in-project file to the user-local store once."""
    if storage_path.exists() or not LEGACY_AGENTS_PATH.exists():
        return
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(LEGACY_AGENTS_PATH), str(storage_path))
    legacy_dir = LEGACY_AGENTS_PATH.parent
    if legacy_dir.exists() and not any(legacy_dir.iterdir()):
        legacy_dir.rmdir()


class AgentStore:
    """Load and save custom agents as JSON on disk."""

    def __init__(self, storage_path: Path) -> None:
        self.storage_path = storage_path
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            self._write_all([])

    def list_agents(self) -> List[CustomAgentProfile]:
        """Return all saved agents sorted by name."""
        agents = [self._from_dict(item) for item in self._read_all()]
        return sorted(agents, key=lambda agent: agent.name.lower())

    def get_by_id(self, agent_id: str) -> Optional[CustomAgentProfile]:
        """Find one agent by id."""
        if not agent_id:
            return None
        for agent in self.list_agents():
            if agent.id == agent_id:
                return agent
        return None

    def save(
        self,
        name: str,
        description: str,
        system_prompt: str,
        allowed_tools: List[str],
        preferred_mode: str,
        agent_id: Optional[str] = None,
    ) -> CustomAgentProfile:
        """
        Create or update an agent profile.

        Args:
            name: Display name (must be unique).
            description: Short summary shown in the UI.
            system_prompt: Instructions injected as the system message.
            allowed_tools: Legacy tool list kept for saved-agent compatibility.
            preferred_mode: Default chat mode when this agent is selected.
            agent_id: Existing id to update; omit to create a new agent.
        """
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Agent name is required.")
        if not system_prompt.strip():
            raise ValueError("System prompt is required.")

        tools = [tool for tool in allowed_tools if tool in DEFAULT_TOOLS]
        if not tools:
            tools = list(DEFAULT_TOOLS)

        mode = preferred_mode if preferred_mode in VALID_MODES else "Web RAG"

        agents = self.list_agents()
        for existing in agents:
            if existing.name.lower() == clean_name.lower() and existing.id != agent_id:
                raise ValueError(f"An agent named '{clean_name}' already exists.")

        if agent_id:
            updated: List[CustomAgentProfile] = []
            saved: Optional[CustomAgentProfile] = None
            for existing in agents:
                if existing.id == agent_id:
                    saved = CustomAgentProfile(
                        id=agent_id,
                        name=clean_name,
                        description=description.strip(),
                        system_prompt=system_prompt.strip(),
                        allowed_tools=tools,
                        preferred_mode=mode,
                    )
                    updated.append(saved)
                else:
                    updated.append(existing)
            if saved is None:
                raise ValueError("Agent not found.")
            self._write_all(updated)
            return saved

        profile = CustomAgentProfile(
            id=str(uuid4()),
            name=clean_name,
            description=description.strip(),
            system_prompt=system_prompt.strip(),
            allowed_tools=tools,
            preferred_mode=mode,
        )
        agents.append(profile)
        self._write_all(agents)
        return profile

    def delete(self, agent_id: str) -> bool:
        """Delete an agent by id. Returns True if removed."""
        if not agent_id:
            return False
        agents = self.list_agents()
        remaining = [agent for agent in agents if agent.id != agent_id]
        if len(remaining) == len(agents):
            return False
        self._write_all(remaining)
        return True

    def dropdown_choices(self) -> List[tuple[str, str]]:
        """Gradio dropdown choices as (label, value) pairs."""
        return [("Default (no custom agent)", "")] + [
            (agent.name, agent.id) for agent in self.list_agents()
        ]

    def _read_all(self) -> List[dict]:
        """Read raw JSON records from disk."""
        try:
            payload = json.loads(self.storage_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        if not isinstance(payload, list):
            return []
        return payload

    def _write_all(self, agents: List[CustomAgentProfile]) -> None:
        """Persist agents to disk."""
        data = [self._to_dict(agent) for agent in agents]
        self.storage_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def _to_dict(agent: CustomAgentProfile) -> dict:
        return {
            "id": agent.id,
            "name": agent.name,
            "description": agent.description,
            "system_prompt": agent.system_prompt,
            "allowed_tools": agent.allowed_tools,
            "preferred_mode": agent.preferred_mode,
        }

    @staticmethod
    def _from_dict(data: dict) -> CustomAgentProfile:
        tools = data.get("allowed_tools") or list(DEFAULT_TOOLS)
        tools = [tool for tool in tools if tool in DEFAULT_TOOLS] or list(DEFAULT_TOOLS)
        mode = data.get("preferred_mode", "Web RAG")
        if mode not in VALID_MODES:
            mode = "Web RAG"
        return CustomAgentProfile(
            id=str(data.get("id", uuid4())),
            name=str(data.get("name", "Unnamed")),
            description=str(data.get("description", "")),
            system_prompt=str(data.get("system_prompt", "")),
            allowed_tools=tools,
            preferred_mode=mode,
        )
