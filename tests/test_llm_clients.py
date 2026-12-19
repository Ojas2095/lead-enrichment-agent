"""Check the exact request payloads each structured-output strategy sends, and repair logic."""

import json
from types import SimpleNamespace

import pytest

from lead_enricher.llm.anthropic_client import AnthropicClient
from lead_enricher.llm.base import LLMError
from lead_enricher.llm.openai_compat import OpenAICompatClient
from lead_enricher.llm.pricing import estimate_cost
from lead_enricher.models import LinkSelection

GOOD = {"urls": ["https://a.com/team"], "reason": "people"}


def _resp(content=None, tool_args=None, p=100, c=20):
    tool_calls = None
    if tool_args is not None:
        tool_calls = [SimpleNamespace(function=SimpleNamespace(arguments=tool_args))]
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                           usage=SimpleNamespace(prompt_tokens=p, completion_tokens=c))


class FakeChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


async def test_json_schema_mode_payload():
    fake = FakeChat([_resp(json.dumps(GOOD))])
    client = OpenAICompatClient("openai", "gpt-4o-mini", "k", None, "json_schema", client=fake)
    sel, usage = await client.structured("sys", "user", LinkSelection, "next_pages")
    rf = fake.requests[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"]["additionalProperties"] is False
    assert sel.urls == GOOD["urls"] and usage.total_tokens == 120


async def test_tool_mode_payload():
    fake = FakeChat([_resp(tool_args=json.dumps(GOOD))])
    client = OpenAICompatClient("groq", "m", "k", None, "tool", client=fake)
    sel, _ = await client.structured("sys", "user", LinkSelection, "next_pages")
    req = fake.requests[0]
    assert req["tool_choice"]["function"]["name"] == "next_pages"
    assert sel.reason == "people"


async def test_json_object_mode_repairs_invalid_output():
    fake = FakeChat([_resp("```json\n{\"urls\": \"oops\"}\n```"), _resp(json.dumps(GOOD))])
    client = OpenAICompatClient("groq", "m", "k", None, "json_object", client=fake)
    sel, usage = await client.structured("sys", "user", LinkSelection, "next_pages")
    assert sel.urls == GOOD["urls"]
    assert usage.calls == 2
    assert "JSON Schema" in fake.requests[0]["messages"][0]["content"]
    assert "did not validate" in fake.requests[1]["messages"][-1]["content"]


async def test_unsupported_mode_downgrades_to_json_object():
    import httpx
    from openai import BadRequestError

    err = BadRequestError("response_format json_schema not supported",
                          response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                          body=None)
    fake = FakeChat([err, _resp(json.dumps(GOOD))])
    client = OpenAICompatClient("ollama", "m", "k", None, "json_schema", client=fake)
    await client.structured("sys", "user", LinkSelection, "next_pages")
    assert fake.requests[1]["response_format"] == {"type": "json_object"}


async def test_gives_up_after_repairs():
    fake = FakeChat([_resp("not json")] * 3)
    client = OpenAICompatClient("groq", "m", "k", None, "json_object", client=fake)
    with pytest.raises(LLMError):
        await client.structured("sys", "user", LinkSelection, "next_pages")


async def test_anthropic_forced_tool_call():
    block = SimpleNamespace(type="tool_use", id="t1", input=GOOD)
    resp = SimpleNamespace(content=[block], usage=SimpleNamespace(input_tokens=50,
                                                                    output_tokens=10))
    calls = []

    async def create(**kw):
        calls.append(kw)
        return resp

    fake = SimpleNamespace(messages=SimpleNamespace(create=create))
    client = AnthropicClient("claude-haiku-4-5", "k", client=fake)
    sel, usage = await client.structured("sys", "user", LinkSelection, "next_pages")
    assert calls[0]["tool_choice"] == {"type": "tool", "name": "next_pages"}
    assert sel.urls == GOOD["urls"] and usage.prompt_tokens == 50


def test_cost_estimates():
    assert estimate_cost("openai", "gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert estimate_cost("ollama", "llama3.1:8b", 10**6, 10**6) == 0.0
    assert estimate_cost("groq", "unknown-model", 10, 10) is None
    assert estimate_cost("groq", "unknown-model", 10**6, 0, (1.0, 2.0)) == 1.0


def test_factory_requires_key_and_wraps_client():
    from lead_enricher.config import Settings
    from lead_enricher.llm.factory import ConcurrencyLimitedLLM, build_llm

    with pytest.raises(LLMError):
        build_llm(Settings(provider="groq", api_key=None))
    llm = build_llm(Settings(provider="groq", api_key="k", base_url="https://x/v1"))
    assert isinstance(llm, ConcurrencyLimitedLLM) and llm.provider == "groq"


async def test_groq_json_validate_failed_is_retried():
    import httpx
    from openai import BadRequestError

    err = BadRequestError("Error code: 400 - {'error': {'code': 'json_validate_failed'}}",
                          response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                          body=None)
    fake = FakeChat([err, _resp(json.dumps(GOOD))])
    client = OpenAICompatClient("groq", "m", "k", None, "json_object", client=fake)
    sel, _ = await client.structured("sys", "user", LinkSelection, "next_pages")
    assert sel.urls == GOOD["urls"]
    assert len(fake.requests) == 2


async def test_json_mode_rejected_falls_back_to_plain_prompt():
    import httpx
    from openai import BadRequestError

    err = BadRequestError("response_format json_object is not supported",
                          response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                          body=None)
    fake = FakeChat([err, _resp("```json\n" + json.dumps(GOOD) + "\n```")])
    client = OpenAICompatClient("gemini", "m", "k", None, "json_object", client=fake)
    sel, _ = await client.structured("sys", "user", LinkSelection, "next_pages")
    assert sel.urls == GOOD["urls"]
    assert "response_format" not in fake.requests[1]
    assert "JSON Schema" in fake.requests[1]["messages"][0]["content"]


def test_gemini_provider_settings(monkeypatch):
    from lead_enricher.config import load_settings

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    s = load_settings(env_file=None, provider="gemini")
    assert s.api_key == "g-key"
    assert s.model == "gemini-2.5-flash" and s.structured_mode == "json_object"
    assert s.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
