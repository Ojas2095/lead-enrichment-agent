"""Turn a Pydantic model into a JSON Schema accepted by strict structured-output APIs.

OpenAI's ``strict: true`` mode requires: every object has ``additionalProperties: false``,
every property is listed in ``required`` (optional = nullable), and unsupported keywords
(``default``, numeric bounds, ``format``) are absent. Validation that the schema can't express
(e.g. clamping the confidence to [0, 1]) is done by Pydantic validators after parsing.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

_UNSUPPORTED = {"default", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                "format", "minLength", "maxLength", "pattern", "minItems", "maxItems"}


def _walk(node: Any) -> Any:
    if isinstance(node, dict):
        node = {k: _walk(v) for k, v in node.items() if k not in _UNSUPPORTED}
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties", {})
            node["additionalProperties"] = False
            node["required"] = list(props.keys())
        return node
    if isinstance(node, list):
        return [_walk(v) for v in node]
    return node


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    return _walk(copy.deepcopy(model.model_json_schema()))


def plain_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Readable schema for prompt-embedding (json_object mode) and Anthropic tools."""
    return strict_json_schema(model)
