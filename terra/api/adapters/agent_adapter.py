"""Model-agnostic agent integration adapter for Terra (WS6).

Terra is the *memory layer* — it does not run an LLM. Agents (Claude, a local
vLLM model, a CrewAI crew, …) connect **to** Terra. This module is the clean
substrate over which they hand memory to one another (the hibiscus handoff):

* :class:`TerraMemoryAdapter` wraps a :class:`~terra.api.sdk.TerraClient` and
  exposes a small set of high-level verbs — ``remember``, ``recall``,
  ``recall_context``, ``handoff`` — that any agent loop can call.
* It emits **tool specifications** in both Anthropic and OpenAI/CrewAI shapes
  so an agent can call Terra as a native tool, and :meth:`dispatch` routes a
  tool call to the right verb.

Nothing here imports an LLM SDK; the agent owns the model. The reference loops
in the docstrings show how a Claude-style or CrewAI-style agent plugs in.

Reference — a Claude tool-use loop (model id is the caller's choice, e.g.
``claude-sonnet-4-6``; Terra never picks the model)::

    import anthropic
    from terra.api.sdk import TerraClient
    from terra.api.adapters.agent_adapter import TerraMemoryAdapter

    terra = TerraClient("http://localhost:8000")
    memory = TerraMemoryAdapter(terra, case_id=c, project_id=p, chat_id=ch)
    client = anthropic.Anthropic()

    messages = [{"role": "user", "content": "What did the witness confirm?"}]
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        tools=memory.as_anthropic_tools(),
        messages=messages,
    )
    for block in resp.content:
        if block.type == "tool_use":
            result = memory.dispatch(block.name, block.input)
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result["content"],
                }],
            })

Reference — a CrewAI tool::

    from crewai.tools import tool

    @tool("terra_recall")
    def terra_recall(query: str) -> str:
        '''Search shared agent memory and return cited context.'''
        return memory.recall_context(query)
"""

from __future__ import annotations

from typing import Any

from terra.api.routes import NoteView, SearchMode, SearchResponse
from terra.api.sdk import TerraClient
from terra.core.models import NoteType

__all__ = ["TerraMemoryAdapter", "TOOL_DEFINITIONS"]


# Canonical, model-agnostic tool definitions. Each is rendered into the wire
# shape a given agent framework expects by the ``as_*_tools`` helpers below.
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "terra_remember",
        "description": (
            "Save a memory as an atomic markdown note in shared agent memory. "
            "Use this to persist a fact, decision, or distilled insight so other "
            "agents (and future turns) can retrieve it later."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "body": {
                    "type": "string",
                    "description": "The memory content as markdown.",
                },
                "title": {"type": "string", "description": "Optional short title."},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags for later filtering.",
                },
                "links": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ids of related notes to link to ([[note-id]]).",
                },
            },
            "required": ["body"],
        },
    },
    {
        "name": "terra_recall",
        "description": (
            "Search shared agent memory with hybrid retrieval (semantic + keyword "
            "+ metadata filter) and return ranked, cited results. Use this before "
            "answering to ground responses in prior memory."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for."},
                "limit": {
                    "type": "integer",
                    "description": "Max results (default 5).",
                    "minimum": 1,
                    "maximum": 50,
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict to notes carrying all these tags.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "terra_get_note",
        "description": "Fetch the full content of a single memory note by its id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {"type": "string", "description": "The note id."},
            },
            "required": ["note_id"],
        },
    },
]


class TerraMemoryAdapter:
    """High-level, model-agnostic memory verbs over a :class:`TerraClient`.

    The adapter is bound to a single ``case/project/chat`` scope, which is where
    new memories are written and (by default) where recall is scoped. This scope
    is the unit other agents pick up — point a second agent at the same scope and
    it reads the first agent's memory directly (the agent-to-agent handoff).

    Args:
        client: A configured Terra SDK client.
        case_id: Case scope for writes and default recall filter.
        project_id: Project scope.
        chat_id: Chat scope (where notes are written).
    """

    def __init__(
        self,
        client: TerraClient,
        *,
        case_id: str,
        project_id: str,
        chat_id: str,
    ) -> None:
        self._client = client
        self.case_id = case_id
        self.project_id = project_id
        self.chat_id = chat_id

    # -- high-level verbs ---------------------------------------------------
    def remember(
        self,
        body: str,
        *,
        title: str | None = None,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        type: NoteType | str = NoteType.memory,
    ) -> NoteView:
        """Persist a distilled memory note into the bound scope's memory/ folder.

        Writes go through the write path with ``memory=True`` so the note lands
        in the chat's per-conversation ``memory/`` folder — the saved context
        other agents traverse, distinct from the chat's working notes.
        """

        return self._client.write_note(
            self.case_id,
            self.project_id,
            self.chat_id,
            body=body,
            type=type,
            title=title,
            tags=tags,
            links=links,
            memory=True,
        )

    def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        tags: list[str] | None = None,
        mode: SearchMode = "hybrid",
        scope_to_case: bool = True,
    ) -> SearchResponse:
        """Hybrid-search memory; returns ranked results with provenance.

        Args:
            query: The natural-language query.
            limit: Maximum number of results.
            tags: Optional tag filter.
            mode: Retrieval mode (hybrid/dense/keyword).
            scope_to_case: If True, restrict to the adapter's case; if False,
                search across all cases the server exposes.
        """

        return self._client.search(
            query,
            case_id=self.case_id if scope_to_case else None,
            tags=tags,
            limit=limit,
            mode=mode,
        )

    def recall_context(
        self,
        query: str,
        *,
        limit: int = 5,
        tags: list[str] | None = None,
    ) -> str:
        """Recall and format results as a citation-annotated context block.

        The returned string is ready to drop into an agent prompt: each excerpt
        carries its provenance (file path + git rev + note id), preserving
        Terra's auditability promise into the model's context window.
        """

        response = self.recall(query, limit=limit, tags=tags)
        if not response.results:
            return f'No memory found for "{query}".'

        lines = [f'Relevant memory for "{query}":', ""]
        for i, result in enumerate(response.results, start=1):
            prov = result.provenance
            rev = prov.git_rev or "working-tree"
            crumb = " > ".join(prov.heading_breadcrumb)
            header = f"[{i}] note {result.note_id}"
            if crumb:
                header += f" ({crumb})"
            lines.append(header)
            lines.append(result.snippet.strip())
            lines.append(f"    — source: {prov.file_path}@{rev}")
            lines.append("")
        return "\n".join(lines).rstrip()

    def get_note(self, note_id: str) -> NoteView:
        """Fetch a single memory note by id (content + provenance)."""

        return self._client.get_note(note_id)

    def handoff(self, summary: str, *, tags: list[str] | None = None) -> NoteView:
        """Write a distilled handoff note for the next agent to pick up.

        A thin, intent-revealing wrapper over :meth:`remember`, tagged and typed
        for agent-to-agent handoff.
        """

        handoff_tags = ["handoff", *(tags or [])]
        return self.remember(
            summary, title="Agent handoff", tags=handoff_tags, type=NoteType.summary
        )

    # -- tool-spec rendering ------------------------------------------------
    @staticmethod
    def as_anthropic_tools() -> list[dict[str, Any]]:
        """Return tool specs in Anthropic Messages API shape (name/input_schema)."""

        return [dict(tool) for tool in TOOL_DEFINITIONS]

    @staticmethod
    def as_openai_tools() -> list[dict[str, Any]]:
        """Return tool specs in OpenAI/CrewAI function-calling shape."""

        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in TOOL_DEFINITIONS
        ]

    # -- tool dispatch ------------------------------------------------------
    def dispatch(self, tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool call by name and return a tool-result payload.

        The return shape — ``{"content": str, "data": ...}`` — is convenient for
        both Anthropic ``tool_result`` blocks (use ``content``) and OpenAI
        ``tool`` messages.

        Raises:
            ValueError: if ``tool_name`` is not a recognised Terra tool.
        """

        if tool_name == "terra_remember":
            view = self.remember(
                body=tool_input["body"],
                title=tool_input.get("title"),
                tags=tool_input.get("tags"),
                links=tool_input.get("links"),
            )
            return {
                "content": f"Saved memory as note {view.note.id}.",
                "data": view.model_dump(mode="json"),
            }

        if tool_name == "terra_recall":
            context = self.recall_context(
                tool_input["query"],
                limit=int(tool_input.get("limit", 5)),
                tags=tool_input.get("tags"),
            )
            return {"content": context}

        if tool_name == "terra_get_note":
            view = self.get_note(tool_input["note_id"])
            return {
                "content": view.note.body,
                "data": view.model_dump(mode="json"),
            }

        raise ValueError(f"Unknown Terra tool: {tool_name!r}")
