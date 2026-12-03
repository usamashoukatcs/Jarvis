"""Agent-loop tests against a scripted fake of the Anthropic client (no network, no cost)."""

from types import SimpleNamespace as NS

import anthropic
import httpx2 as httpx
import pytest

from jarvis.assistant import Assistant
from jarvis.brains import ClaudeBrain, HybridBrain, OfflineBrain


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def response(*blocks, stop="end_turn"):
    usage = NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0)
    return NS(content=list(blocks), stop_reason=stop, usage=usage)


class FakeClient:
    """Replays scripted responses and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_tool_loop_runs_tools_and_returns_final_text(registry, ctx):
    client = FakeClient(
        response(
            text("Let me check."),
            tool_use("t1", "calculate", expression="6*7"),
            tool_use("t2", "get_datetime"),
            stop="tool_use",
        ),
        response(text("6 times 7 is 42.")),
    )
    seen = []
    brain = ClaudeBrain(registry, ctx, client=client, observer=seen.append)
    reply = brain.respond("what's 6*7 and what time is it")

    assert reply.text == "6 times 7 is 42."
    assert [t.name for t in reply.tools] == ["calculate", "get_datetime"]
    assert [t.name for t in seen] == ["calculate", "get_datetime"]
    results = client.requests[1]["messages"][-1]
    assert results["role"] == "user"
    assert [r["tool_use_id"] for r in results["content"]] == ["t1", "t2"]
    assert results["content"][0]["content"] == "42"
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"] == {"effort": "low"}
    assert req["fallbacks"] == "default"
    assert client.requests[0]["system"] == client.requests[1]["system"]
    assert client.requests[0]["tools"] == client.requests[1]["tools"]


def test_tool_errors_are_reported_to_model(registry, ctx):
    client = FakeClient(
        response(tool_use("t1", "calculate", expression="1/0"), stop="tool_use"),
        response(text("You can't divide by zero.")),
    )
    reply = ClaudeBrain(registry, ctx, client=client).respond("1/0?")
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True and "Division by zero" in result["content"]
    assert reply.tools[0].ok is False


def test_unknown_tool_does_not_crash(registry, ctx):
    client = FakeClient(
        response(tool_use("t1", "launch_missiles"), stop="tool_use"),
        response(text("I can't do that.")),
    )
    reply = ClaudeBrain(registry, ctx, client=client).respond("launch")
    assert reply.text == "I can't do that."
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_relevant_memories_are_attached_to_the_turn(registry, ctx, store):
    store.remember("My IELTS exam is on 12 March")
    client = FakeClient(response(text("It's on 12 March.")))
    ClaudeBrain(registry, ctx, client=client).respond("when is my ielts exam?")
    sent = client.requests[0]["messages"][0]["content"]
    assert "<possibly_relevant_memories>" in sent and "12 March" in sent


def test_refusal_and_round_limit(registry, ctx, config):
    brain = ClaudeBrain(registry, ctx, client=FakeClient(response(stop="refusal")))
    assert "can't help" in brain.respond("x").text

    config.max_tool_rounds = 2
    looping = FakeClient(
        *[response(tool_use(f"t{i}", "get_datetime"), stop="tool_use") for i in range(2)]
    )
    reply = ClaudeBrain(registry, ctx, client=looping).respond("loop forever")
    assert "narrow the request" in reply.text and len(reply.tools) == 2


def test_history_is_rolled_back_when_the_api_fails(registry, ctx):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client = FakeClient(anthropic.APIConnectionError(request=req), response(text("hi")))
    brain = ClaudeBrain(registry, ctx, client=client)
    with pytest.raises(anthropic.APIConnectionError):
        brain.respond("first")
    assert brain.messages == []
    brain.respond("second")
    assert len(brain.messages) == 2


def test_hybrid_falls_back_to_offline(registry, ctx):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client = FakeClient(anthropic.APIConnectionError(request=req))
    online = ClaudeBrain(registry, ctx, client=client)
    hybrid = HybridBrain(online, OfflineBrain(registry, ctx))
    reply = hybrid.respond("what is 25 times 4")
    assert reply.text == "[offline: no connection] 100"
    assert reply.brain == "offline"


def test_hybrid_handles_goodbye_locally(registry, ctx):
    client = FakeClient()
    hybrid = HybridBrain(ClaudeBrain(registry, ctx, client=client), OfflineBrain(registry, ctx))
    assert hybrid.respond("bye jarvis").should_exit
    assert client.requests == []


def test_offline_brain_asks_for_missing_slots(registry, ctx):
    brain = OfflineBrain(registry, ctx)
    assert "Which city" in brain.respond("how is the weather").text
    assert brain.respond("remember that my gre score is 320").tools[0].name == "remember"
    assert "320" in brain.respond("what was my gre score").text


def test_assistant_logs_turns(config):
    client = FakeClient(response(text("Hello!")))
    with Assistant(config, mode="claude", client=client) as jarvis:
        assert jarvis.ask("hi").text == "Hello!"
        assert jarvis.memory.stats()["turns"] == 2
