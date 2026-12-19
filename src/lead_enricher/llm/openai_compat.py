"""OpenAI-compatible chat client (OpenAI, Groq, Together, Ollama all speak this API).

Three structured-output strategies, chosen per provider (override with LLM_STRUCTURED_MODE):

* ``json_schema`` - native constrained decoding against a strict JSON Schema (OpenAI, Ollama).
* ``tool``        - a forced function call whose parameters are the schema.
* ``json_object`` - JSON mode + the schema embedded in the prompt (most portable).
* ``plain``       - no response_format at all, schema in the prompt; last resort for endpoints
  that reject JSON mode. Pydantic validation still applies.

Whatever the strategy, the response is validated with Pydantic. If validation fails, the
validation errors are sent back to the model for a bounded number of repair attempts.
If the provider rejects the strategy itself (400), the client downgrades to ``json_object``,
then to ``plain``.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, ValidationError

from .base import LLMError, T, Usage
from .schema import strict_json_schema

log = logging.getLogger(__name__)


def _extract_json(text: str) -> str:
    """Tolerate code fences or prose around a JSON object."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1 :] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


class OpenAICompatClient:
    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str | None,
        base_url: str | None,
        mode: str = "json_schema",
        repair_attempts: int = 2,
        timeout: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.mode = mode
        self.repair_attempts = repair_attempts
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(
                api_key=api_key or "not-needed", base_url=base_url, timeout=timeout,
                max_retries=4,  # SDK retries 429/5xx/connection errors with backoff
            )
        self._client = client

    def _request_kwargs(
        self, messages: list[dict[str, Any]], schema: type[BaseModel], name: str, mode: str
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        js = strict_json_schema(schema)
        if mode == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": js, "strict": True},
            }
        elif mode == "tool":
            kwargs["tools"] = [{
                "type": "function",
                "function": {"name": name, "description": f"Return the {name} result.",
                             "parameters": js},
            }]
            kwargs["tool_choice"] = {"type": "function", "function": {"name": name}}
        elif mode == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs  # "plain": no response_format; the prompt carries the schema

    @staticmethod
    def _schema_instruction(schema: type[BaseModel]) -> str:
        return (
            "Respond with a single JSON object (no prose, no code fences) that validates "
            "against this JSON Schema:\n" + json.dumps(strict_json_schema(schema))
        )

    @staticmethod
    def _content(response: Any, mode: str) -> str:
        msg = response.choices[0].message
        if mode == "tool" and getattr(msg, "tool_calls", None):
            return msg.tool_calls[0].function.arguments or ""
        return msg.content or ""

    async def structured(
        self, system: str, user: str, schema: type[T], name: str
    ) -> tuple[T, Usage]:
        from openai import BadRequestError

        usage = Usage()
        mode = self.mode
        sys_prompt = system if mode not in ("json_object", "plain") else system + "\n\n" + \
            self._schema_instruction(schema)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user},
        ]
        last_error = ""
        attempt = 0
        while attempt <= self.repair_attempts:
            try:
                response = await self._client.chat.completions.create(
                    **self._request_kwargs(messages, schema, name, mode)
                )
            except BadRequestError as exc:
                # Groq answers 400 "json_validate_failed" when the model emitted broken JSON in
                # JSON mode. That's a bad generation, not a bad request: spend a repair attempt.
                if "json_validate_failed" in str(exc) and attempt < self.repair_attempts:
                    last_error = "provider rejected the generated JSON (json_validate_failed)"
                    log.info("%s: %s, retrying", self.provider, last_error)
                    attempt += 1
                    continue
                if mode != "plain":
                    fallback = "plain" if mode == "json_object" else "json_object"
                    log.warning("%s rejected %s mode (%s); falling back to %s",
                                self.provider, mode, str(exc)[:120], fallback)
                    mode = fallback
                    messages[0]["content"] = system + "\n\n" + self._schema_instruction(schema)
                    continue
                raise LLMError(f"{self.provider} bad request: {str(exc)[:200]}") from exc
            except Exception as exc:  # noqa: BLE001 - SDK already retried transient errors
                raise LLMError(f"{self.provider} API error: {type(exc).__name__}: "
                               f"{str(exc)[:200]}") from exc

            u = getattr(response, "usage", None)
            usage.add(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))
            raw = self._content(response, mode)
            try:
                return schema.model_validate_json(_extract_json(raw)), usage
            except (ValidationError, ValueError) as exc:
                last_error = str(exc)[:1500]
                log.info("validation failed (attempt %d): %s", attempt + 1, last_error[:200])
                messages.append({"role": "assistant", "content": raw[:6000]})
                messages.append({
                    "role": "user",
                    "content": "That output did not validate against the schema. Errors:\n"
                    f"{last_error}\nReturn the corrected JSON object only.",
                })
                attempt += 1
        raise LLMError(f"structured output invalid after {self.repair_attempts} repairs: "
                       f"{last_error[:300]}")
