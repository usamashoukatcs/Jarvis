"""LLM brain: a hand-written agent loop over the Claude Messages API.

Each user turn:
1. Retrieve relevant long-term memories (BM25) and attach them to the turn.
2. Call Claude with every registered tool. Claude decides which tools to use.
3. Execute requested tools locally (asking the user before risky ones),
   return *all* results in one message, and loop until Claude answers.

History is kept append-only and the system prompt and tool list never change
during a session, so the prompt cache prefix stays valid turn after turn.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from jarvis.brains.base import Reply, ToolObserver, ToolTrace
from jarvis.tools import ToolContext, ToolError, ToolRegistry

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are Jarvis, a personal assistant running on the user's own computer. You \
speak concisely and warmly, like a capable aide: usually one to three sentences, \
because replies may be read aloud. Use plain text without Markdown.

You have tools for time, math, unit conversion, weather, Wikipedia, files, the \
computer's status, opening websites and apps, reminders, and long-term memory.
- Use a tool whenever it gives a more accurate answer than memory would; \
always use `calculate` for arithmetic and `get_datetime` for anything about now.
- When the user shares a lasting personal fact, preference or deadline, save it \
with `remember`. When a question may depend on something they told you before, \
check `recall` first.
- If a tool fails, say so plainly and suggest what to try instead.
- Some actions ask the user for permission. If they decline, accept that and \
do not retry the same action.
"""

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeBrain:
    name = "claude"

    def __init__(
        self,
        registry: ToolRegistry,
        ctx: ToolContext,
        client: Any = None,
        observer: ToolObserver | None = None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.registry, self.ctx, self.observer = registry, ctx, observer
        self.config = ctx.config
        self.tools = registry.anthropic_tools()
        self.messages: list[dict[str, Any]] = []
        self.usage = {"input": 0, "output": 0, "cache_read": 0}

    def reset(self) -> None:
        self.messages = []

    def _memory_context(self, text: str) -> str:
        if self.ctx.memory is None:
            return ""
        hits = self.ctx.memory.recall(text, k=3)
        if not hits:
            return ""
        lines = "\n".join(f"- {m.text}" for m in hits)
        return f"<possibly_relevant_memories>\n{lines}\n</possibly_relevant_memories>\n\n"

    def _create(self):
        return self.client.beta.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=SYSTEM_PROMPT,
            tools=self.tools,
            messages=self.messages,
            output_config={"effort": self.config.effort},
            cache_control={"type": "ephemeral"},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )

    def respond(self, text: str) -> Reply:
        start = len(self.messages)
        self.messages.append({"role": "user", "content": self._memory_context(text) + text})
        traces: list[ToolTrace] = []
        try:
            return self._loop(traces)
        except Exception:
            del self.messages[start:]
            raise

    def _loop(self, traces: list[ToolTrace]) -> Reply:
        for _ in range(self.config.max_tool_rounds):
            response = self._create()
            self._track(response.usage)
            self.messages.append({"role": "assistant", "content": response.content})
            stop = response.stop_reason

            if stop == "refusal":
                return Reply("I can't help with that request.", self.name, traces)
            if stop == "pause_turn":
                continue
            if stop != "tool_use":
                reply = _text_of(response.content)
                if stop == "max_tokens":
                    reply += " [reply cut short]"
                return Reply(reply or "(no reply)", self.name, traces)

            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                trace = self._run_tool(block.name, block.input)
                traces.append(trace)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": trace.result,
                        "is_error": not trace.ok,
                    }
                )
            self.messages.append({"role": "user", "content": results})

        return Reply(
            "I've used a lot of steps on this without finishing; could you narrow the request?",
            self.name,
            traces,
        )

    def _run_tool(self, name: str, raw_input: Any) -> ToolTrace:
        args = raw_input if isinstance(raw_input, dict) else _parse_json(raw_input)
        try:
            result = self.registry.call(name, args, self.ctx)
            trace = ToolTrace(name, args, result, ok=True)
        except ToolError as exc:
            trace = ToolTrace(name, args, f"Error: {exc}", ok=False)
        log.info("tool %s(%s) -> %s", name, args, trace.result[:200])
        if self.observer:
            self.observer(trace)
        return trace

    def _track(self, usage: Any) -> None:
        if usage is None:
            return
        self.usage["input"] += getattr(usage, "input_tokens", 0) or 0
        self.usage["output"] += getattr(usage, "output_tokens", 0) or 0
        self.usage["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0


def _text_of(content: list[Any]) -> str:
    return "".join(b.text for b in content if getattr(b, "type", None) == "text").strip()


def _parse_json(raw: Any) -> dict:
    try:
        value = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}
