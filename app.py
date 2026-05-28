"""Web entrypoint for local AI chat with Ollama + internet RAG + custom agents."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gradio as gr

# Quiet third-party noise from Gradio/pandas (not actionable in this app).
warnings.filterwarnings("ignore", message=".*no_silent_downcasting.*")
warnings.filterwarnings("ignore", message=".*copy keyword is deprecated.*")
warnings.filterwarnings("ignore", message=".*Pandas4Warning.*")
warnings.filterwarnings("ignore", message=".*value passed into gr\\.Dropdown.*")
warnings.filterwarnings("ignore", message=".*renamed to `ddgs`.*")
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"gradio\.routes",
)
warnings.filterwarnings("ignore", category=UserWarning, module=r"gradio\.components\.dropdown")

from src.local_ai_chat.agent import AgentService
from src.local_ai_chat.agent_store import AgentStore, DEFAULT_TOOLS, VALID_MODES
from src.local_ai_chat.chat_service import ChatService
from src.local_ai_chat.config import AppConfig
from src.local_ai_chat.ollama_client import OllamaClient
from src.local_ai_chat.rag_pipeline import WebRagPipeline
from src.local_ai_chat.rag_store import InMemoryRagStore
from src.local_ai_chat.web_ingest import WebIngestService
from src.local_ai_chat.web_search import WebSearchService

ChatHistory = List[Dict[str, str]]
ChatPairs = List[Tuple[str, str]]
AGENTS_PATH = Path(__file__).resolve().parent / "data" / "agents.json"
CREATE_NEW_LABEL = "— Create new agent —"


def _message_content(message: Any) -> str:
    """Extract plain text from a Gradio chat message."""
    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts).strip()
    return str(content)


def messages_to_pairs(history: ChatHistory | None) -> ChatPairs:
    """Convert Gradio messages history into (user, assistant) pairs."""
    pairs: ChatPairs = []
    pending_user: str | None = None
    for message in history or []:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", "")
        text = _message_content(message)
        if role == "user":
            pending_user = text
        elif role == "assistant" and pending_user is not None:
            pairs.append((pending_user, text))
            pending_user = None
    return pairs


def append_turn(history: ChatHistory | None, user_message: str, answer: str) -> ChatHistory:
    """Append one user/assistant exchange in Gradio messages format."""
    updated = list(history or [])
    updated.append({"role": "user", "content": user_message})
    updated.append({"role": "assistant", "content": answer})
    return updated


def build_chat_service() -> ChatService:
    """Wire all components with explicit dependency construction."""
    config = AppConfig()
    ollama_client = OllamaClient(
        base_url=config.ollama_base_url,
        chat_model=config.chat_model,
        embedding_model=config.embedding_model,
    )
    web_search_service = WebSearchService(result_limit=config.search_results_limit)
    web_ingest_service = WebIngestService(max_chars=config.max_web_chars)
    rag_store = InMemoryRagStore(
        ollama_client=ollama_client,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    rag_pipeline = WebRagPipeline(
        search_service=web_search_service,
        ingest_service=web_ingest_service,
        rag_store=rag_store,
    )
    agent_service = AgentService(
        config=config,
        ollama_client=ollama_client,
        web_search_service=web_search_service,
        web_rag_pipeline=rag_pipeline,
    )
    return ChatService(
        config=config,
        ollama_client=ollama_client,
        rag_pipeline=rag_pipeline,
        agent_service=agent_service,
    )


def _dropdown_update(
    choices: List[Any],
    value: str | None,
    *,
    allow_custom: bool = False,
) -> dict:
    """Return gr.update with value guaranteed to exist in choices."""
    merged = list(choices)
    is_labeled = bool(merged) and isinstance(merged[0], (list, tuple)) and len(merged[0]) == 2

    if is_labeled:
        labeled = [(str(label), str(val)) for label, val in merged]
        valid_values = {val for _, val in labeled}
        safe_value = value or ""
        if safe_value not in valid_values:
            if allow_custom and safe_value:
                labeled.append((safe_value, safe_value))
            else:
                safe_value = labeled[0][1]
        return gr.update(choices=labeled, value=safe_value, allow_custom_value=allow_custom)

    plain = [str(item) for item in merged]
    safe_value = value or ""
    if safe_value and safe_value not in plain:
        if allow_custom:
            plain.append(safe_value)
        else:
            safe_value = plain[0] if plain else ""
    elif not safe_value and plain:
        safe_value = plain[0]
    return gr.update(choices=plain, value=safe_value, allow_custom_value=allow_custom)


def _resolve_agent_id(raw_value: str) -> str:
    """Map dropdown value (id or legacy saved name) to agent id."""
    if not raw_value:
        return ""
    store = AgentStore(AGENTS_PATH)
    for agent in store.list_agents():
        if agent.id == raw_value or agent.name == raw_value:
            return agent.id
    return ""


def _agent_dropdown_update(current_value: str = "") -> dict:
    """Build Gradio update dict for the chat-page agent selector."""
    store = AgentStore(AGENTS_PATH)
    choices = store.dropdown_choices()
    resolved = _resolve_agent_id(current_value)
    return _dropdown_update(choices, resolved, allow_custom=False)


def _model_dropdown_update(models: List[str], current: str) -> dict:
    """Keep custom Ollama model names valid in the dropdown."""
    return _dropdown_update(list(models), current or None, allow_custom=True)


def _builder_pick_update(current_name: str = CREATE_NEW_LABEL) -> dict:
    """Refresh builder agent picker with a safe selected value."""
    choices = _builder_pick_choices()
    resolved = current_name if current_name in choices else CREATE_NEW_LABEL
    return _dropdown_update(choices, resolved)


def _builder_pick_choices() -> List[str]:
    """Choices for the agent builder edit picker."""
    store = AgentStore(AGENTS_PATH)
    return [CREATE_NEW_LABEL] + [agent.name for agent in store.list_agents()]


def build_ui(chat_service: ChatService) -> gr.Blocks:
    """Create Gradio UI with chat and agent builder pages."""
    agent_store = AgentStore(AGENTS_PATH)

    available_models: List[str] = []
    try:
        available_models = chat_service.ollama_client.list_models()
    except Exception:
        available_models = [
            chat_service.ollama_client.chat_model,
            chat_service.ollama_client.embedding_model,
        ]

    unique_models = list(dict.fromkeys(available_models))
    chat_default = chat_service.ollama_client.chat_model
    embed_default = chat_service.ollama_client.embedding_model
    if chat_default not in unique_models:
        unique_models.append(chat_default)
    if embed_default not in unique_models:
        unique_models.append(embed_default)

    with gr.Blocks(title="Local LLM Web RAG Chat") as demo:
        gr.Markdown("# Local AI Chat (Ollama + Internet RAG + Custom Agents)")

        with gr.Tabs():
            with gr.Tab("Chat"):
                agent_choices = agent_store.dropdown_choices()
                initial_agent_id = _resolve_agent_id("")
                custom_agent = gr.Dropdown(
                    choices=agent_choices,
                    value=initial_agent_id,
                    label="Custom Agent",
                    info="Optional persona/instructions created on the Agent Builder tab.",
                    allow_custom_value=True,
                )
                agent_info = gr.Markdown("")
                mode = gr.Radio(
                    choices=list(VALID_MODES),
                    value="Web RAG",
                    label="Chat Mode",
                )
                with gr.Row():
                    chat_model = gr.Dropdown(
                        choices=unique_models,
                        value=chat_default,
                        label="Chat Model",
                        allow_custom_value=True,
                    )
                    embedding_model = gr.Dropdown(
                        choices=unique_models,
                        value=embed_default,
                        label="Embedding Model",
                        allow_custom_value=True,
                    )
                chatbot = gr.Chatbot(label="Conversation")
                msg = gr.Textbox(
                    label="Message",
                    placeholder="Ask something...",
                    lines=1,
                )
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    clear = gr.Button("Clear")

            with gr.Tab("Agent Builder"):
                gr.Markdown(
                    "Create agents with custom system prompts and tools, then select them on the **Chat** tab."
                )
                builder_pick = gr.Dropdown(
                    choices=_builder_pick_choices(),
                    value=CREATE_NEW_LABEL,
                    label="Load agent to edit",
                    allow_custom_value=False,
                )
                edit_agent_id = gr.Textbox(visible=False, value="")
                agent_name = gr.Textbox(label="Agent name", placeholder="e.g. Research Assistant")
                agent_description = gr.Textbox(
                    label="Description",
                    placeholder="What this agent is for",
                    lines=2,
                )
                agent_system_prompt = gr.Textbox(
                    label="System prompt",
                    placeholder="You are a research assistant. Be concise and cite sources.",
                    lines=6,
                )
                agent_tools = gr.CheckboxGroup(
                    choices=DEFAULT_TOOLS,
                    value=list(DEFAULT_TOOLS),
                    label="Enabled tools (Agent mode)",
                )
                agent_preferred_mode = gr.Dropdown(
                    choices=list(VALID_MODES),
                    value="Agent",
                    label="Preferred chat mode",
                    allow_custom_value=False,
                )
                with gr.Row():
                    save_agent_btn = gr.Button("Save agent", variant="primary")
                    delete_agent_btn = gr.Button("Delete agent", variant="stop")
                    new_agent_btn = gr.Button("New / clear form")
                builder_status = gr.Markdown("")

        def show_agent_info(agent_id: str) -> str:
            """Render markdown summary for selected custom agent."""
            if not agent_id:
                return "_Using default system prompt._"
            agent = agent_store.get_by_id(agent_id)
            if not agent:
                return "_Agent not found._"
            tools = ", ".join(agent.allowed_tools) or "none"
            return (
                f"**{agent.name}** — {agent.description or 'No description'}\n\n"
                f"- Preferred mode: `{agent.preferred_mode}`\n"
                f"- Tools: `{tools}`"
            )

        def on_agent_selected(agent_id: str):
            """When chat agent changes, show info and apply preferred mode."""
            resolved_id = _resolve_agent_id(agent_id)
            agent = agent_store.get_by_id(resolved_id) if resolved_id else None
            mode_value = agent.preferred_mode if agent else "Web RAG"
            return (
                show_agent_info(resolved_id),
                gr.update(value=mode_value),
                _agent_dropdown_update(resolved_id),
            )

        def on_submit(
            user_message: str,
            history: ChatHistory | None,
            selected_mode: str,
            selected_chat_model: str,
            selected_embedding_model: str,
            agent_id: str,
        ):
            """Handle one chat turn and update history."""
            user_message = (user_message or "").strip()
            if not user_message:
                return (
                    "",
                    history or [],
                    _model_dropdown_update(unique_models, selected_chat_model),
                    _model_dropdown_update(unique_models, selected_embedding_model),
                )

            chat_service.set_models(
                chat_model=selected_chat_model,
                embedding_model=selected_embedding_model,
            )
            resolved_agent_id = _resolve_agent_id(agent_id)
            agent = agent_store.get_by_id(resolved_agent_id) if resolved_agent_id else None
            answer = chat_service.ask(
                selected_mode,
                user_message,
                messages_to_pairs(history),
                agent=agent,
            )
            return (
                "",
                append_turn(history, user_message, answer),
                _model_dropdown_update(unique_models, selected_chat_model),
                _model_dropdown_update(unique_models, selected_embedding_model),
            )

        def load_builder_form(pick_name: str):
            """Populate builder form from selected agent."""
            if pick_name == CREATE_NEW_LABEL:
                return (
                    "",
                    "",
                    "",
                    "",
                    list(DEFAULT_TOOLS),
                    "Agent",
                    _builder_pick_update(CREATE_NEW_LABEL),
                )
            for agent in agent_store.list_agents():
                if agent.name == pick_name:
                    return (
                        agent.id,
                        agent.name,
                        agent.description,
                        agent.system_prompt,
                        agent.allowed_tools,
                        agent.preferred_mode,
                        _builder_pick_update(pick_name),
                    )
            return (
                "",
                "",
                "",
                "",
                list(DEFAULT_TOOLS),
                "Agent",
                _builder_pick_update(CREATE_NEW_LABEL),
            )

        def clear_builder_form():
            """Reset builder inputs for a new agent."""
            return (
                "",
                "",
                "",
                "",
                list(DEFAULT_TOOLS),
                "Agent",
                _builder_pick_update(CREATE_NEW_LABEL),
                "Ready to create a new agent.",
                _agent_dropdown_update(""),
            )

        def save_agent(
            agent_id: str,
            name: str,
            description: str,
            system_prompt: str,
            tools: List[str],
            preferred_mode: str,
        ):
            """Create or update an agent and refresh dropdowns."""
            try:
                profile = agent_store.save(
                    name=name,
                    description=description,
                    system_prompt=system_prompt,
                    allowed_tools=tools,
                    preferred_mode=preferred_mode,
                    agent_id=agent_id or None,
                )
                msg = f"Saved agent **{profile.name}**."
                return (
                    profile.id,
                    profile.name,
                    profile.description,
                    profile.system_prompt,
                    profile.allowed_tools,
                    profile.preferred_mode,
                    _builder_pick_update(profile.name),
                    msg,
                    _agent_dropdown_update(profile.id),
                )
            except ValueError as exc:
                return (
                    agent_id,
                    name,
                    description,
                    system_prompt,
                    tools,
                    preferred_mode,
                    gr.update(),
                    f"**Error:** {exc}",
                    gr.update(),
                )

        def delete_agent(agent_id: str, pick_name: str):
            """Delete selected agent."""
            if not agent_id:
                return (
                    *clear_builder_form(),
                )
            if not agent_store.delete(agent_id):
                safe_pick = pick_name if pick_name in _builder_pick_choices() else CREATE_NEW_LABEL
                return (
                    agent_id,
                    "",
                    "",
                    "",
                    list(DEFAULT_TOOLS),
                    "Agent",
                    _builder_pick_update(safe_pick),
                    "**Error:** Could not delete agent.",
                    gr.update(),
                )
            return clear_builder_form()

        submit_inputs = [msg, chatbot, mode, chat_model, embedding_model, custom_agent]
        submit_outputs = [msg, chatbot, chat_model, embedding_model]

        custom_agent.change(
            on_agent_selected,
            inputs=[custom_agent],
            outputs=[agent_info, mode, custom_agent],
        )
        msg.submit(on_submit, inputs=submit_inputs, outputs=submit_outputs)
        send.click(on_submit, inputs=submit_inputs, outputs=submit_outputs)
        clear.click(lambda: [], outputs=[chatbot])

        def on_app_load(selected_agent: str):
            """Normalize dropdown state when the UI loads or restores a session."""
            resolved = _resolve_agent_id(selected_agent)
            agent = agent_store.get_by_id(resolved) if resolved else None
            mode_value = agent.preferred_mode if agent else "Web RAG"
            return (
                show_agent_info(resolved),
                _agent_dropdown_update(resolved),
                gr.update(value=mode_value),
            )

        demo.load(
            on_app_load,
            inputs=[custom_agent],
            outputs=[agent_info, custom_agent, mode],
        )

        builder_pick.change(
            load_builder_form,
            inputs=[builder_pick],
            outputs=[
                edit_agent_id,
                agent_name,
                agent_description,
                agent_system_prompt,
                agent_tools,
                agent_preferred_mode,
                builder_pick,
            ],
        )
        new_agent_btn.click(
            clear_builder_form,
            outputs=[
                edit_agent_id,
                agent_name,
                agent_description,
                agent_system_prompt,
                agent_tools,
                agent_preferred_mode,
                builder_pick,
                builder_status,
                custom_agent,
            ],
        )
        save_agent_btn.click(
            save_agent,
            inputs=[
                edit_agent_id,
                agent_name,
                agent_description,
                agent_system_prompt,
                agent_tools,
                agent_preferred_mode,
            ],
            outputs=[
                edit_agent_id,
                agent_name,
                agent_description,
                agent_system_prompt,
                agent_tools,
                agent_preferred_mode,
                builder_pick,
                builder_status,
                custom_agent,
            ],
        )
        delete_agent_btn.click(
            delete_agent,
            inputs=[edit_agent_id, builder_pick],
            outputs=[
                edit_agent_id,
                agent_name,
                agent_description,
                agent_system_prompt,
                agent_tools,
                agent_preferred_mode,
                builder_pick,
                builder_status,
                custom_agent,
            ],
        )

    return demo


if __name__ == "__main__":
    service = build_chat_service()
    ui = build_ui(service)
    ui.launch(server_name="0.0.0.0", server_port=7860)