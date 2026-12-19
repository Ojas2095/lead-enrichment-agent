"""Anthropic client: structured output via a forced tool call whose input_schema is the model."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import ValidationError

from .base import LLMError, T, Usage
from .schema import strict_json_schema

log = logging.getLogger(__name__)


class AnthropicClient:
    def __init__(
        self,
        model: str,
        api_key: str | None,
        repair_attempts: int = 2,
        max_tokens: int = 2048,
        timeout: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.provider = "anthropic"
        self.model = model
        self.repair_attempts = repair_attempts
        self.max_tokens = max_tokens
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=4)
        self._client = client

    async def structured(
        self, system: str, user: str, schema: type[T], name: str
    ) -> tuple[T, Usage]:
        usage = Usage()
        tool: dict[str, Any] = {
            "name": name,
            "description": f"Record the {name} result.",
            "input_schema": strict_json_schema(schema),
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        last_error = ""
        for _attempt in range(self.repair_attempts + 1):
            try:
                resp = await self._client.messages.create(  # type: ignore[call-overload]
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system,
                    messages=messages,
                    tools=[tool],
                    tool_choice={"type": "tool", "name": name},
                )
            except Exception as exc:  # noqa: BLE001 - SDK already retried transient errors
                raise LLMError(f"anthropic API error: {type(exc).__name__}: "
                               f"{str(exc)[:200]}") from exc
            u = getattr(resp, "usage", None)
            usage.add(getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))
            block = next((b for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
            if block is None:
                last_error = "model did not call the tool"
                messages.append({"role": "user", "content": f"You must call the `{name}` tool."})
                continue
            try:
                return schema.model_validate(block.input), usage
            except ValidationError as exc:
                last_error = str(exc)[:1500]
                messages.append({"role": "assistant", "content": [
                    {"type": "tool_use", "id": block.id, "name": name, "input": block.input}
                ]})
                messages.append({"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": f"Validation failed: {last_error}\n"
                               f"Input was: {json.dumps(block.input)[:2000]}\nCall the tool again "
                               "with corrected input.",
                }]})
        raise LLMError(f"anthropic structured output invalid: {last_error[:300]}")
