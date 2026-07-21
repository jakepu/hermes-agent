"""Validation helpers for OpenAI-compatible provider responses."""

from collections.abc import Mapping
from math import isfinite
from numbers import Real
from typing import Any


_PROVIDER_ERROR_SHIMS = frozenset({"Connect timeout, please try again later."})


def is_provider_error_shim_prefix(content: Any) -> bool:
    """Return whether *content* could still become a known complete shim."""
    if not isinstance(content, str):
        return False
    candidate = content.strip()
    return bool(candidate) and any(
        shim.startswith(candidate) for shim in _PROVIDER_ERROR_SHIMS
    )


def is_provider_error_shim(response: Any) -> bool:
    """Return whether *response* is a known HTTP-200 provider failure shim.

    Some OpenAI-compatible routes encode an upstream failure as ordinary
    assistant content.  Match only the complete known sentinel, only when no
    tool call is present, and only when usage does not prove model generation.
    """
    choices = getattr(response, "choices", None)
    if not choices:
        return False

    message = _field(choices[0], "message")
    if isinstance(message, str):
        content = message
        tool_calls = None
    else:
        content = _field(message, "content")
        tool_calls = _field(message, "tool_calls")
    if not isinstance(content, str) or content.strip() not in _PROVIDER_ERROR_SHIMS:
        return False
    if tool_calls:
        return False

    usage = _field(response, "usage")
    for token_field in ("completion_tokens", "output_tokens"):
        token_count = _field(usage, token_field)
        if (
            isinstance(token_count, Real)
            and not isinstance(token_count, bool)
            and isfinite(float(token_count))
            and float(token_count) > 0
        ):
            return False
    return True


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)
