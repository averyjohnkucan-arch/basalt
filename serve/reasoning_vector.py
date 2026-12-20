"""DeepSeek's local effort alias. Only native dispatch can authorize a direction."""
from __future__ import annotations

import logging


class DecodeRequest(dict):
    """Internal request identity. No JSON key can create this type."""


def _level(value):
    return value.strip().lower() if isinstance(value, str) else value


def resolve_vector_effort(req: dict) -> dict:
    """Normalize before rendering. Do not inspect an unloaded or retiring engine."""
    reasoning = req.get("reasoning")
    top = _level(req.get("reasoning_effort"))
    nested = _level(reasoning.get("effort")) if isinstance(reasoning, dict) else None
    if top != "refusal" and nested != "refusal":
        return req
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ValueError("reasoning must be an object")
    if any(level not in (None, "medium", "refusal") for level in (top, nested)):
        raise ValueError("reasoning_effort conflicts with reasoning.effort")
    normalized = {**req, "reasoning_effort": "medium", "reasoning": {**(reasoning or {}), "effort": "medium"}}
    if top == "medium":
        # The lower-priority alias must never enable the direction.
        return {**normalized, "experimental_speed_projection": False}

    template = req.get("chat_template_kwargs")
    if template is None:
        template = {}
    if not isinstance(template, dict):
        raise ValueError("chat_template_kwargs must be an object")
    for source, prefix, key in ((req, "", "enable_thinking"), (reasoning or {}, "reasoning.", "enabled"),
                                (template, "chat_template_kwargs.", "enable_thinking"),
                                (template, "chat_template_kwargs.", "thinking"),
                                (req, "", "experimental_speed_projection")):
        if key in source and source[key] is not True:
            raise ValueError(f"{prefix}{key} must be true with the refusal effort")
    if "reasoning_effort" in template:
        level = _level(template["reasoning_effort"])
        if level not in ("medium", "75") and not (type(level) is int and level == 75):
            raise ValueError("chat_template_kwargs.reasoning_effort conflicts with the refusal effort")
        normalized["chat_template_kwargs"] = {**template, "reasoning_effort": "medium"}
    budget = req.get("reasoning_budget")
    if budget is not None and (type(budget) is not int or budget == 0 or budget < -1):
        raise ValueError("reasoning_budget must be -1 or a positive integer with the refusal effort")
    # Off is fail-safe if the request reaches an engine without the native protocol.
    return DecodeRequest(normalized, experimental_speed_projection=False)


def bind_vector(sampling, info: dict) -> dict:
    """Use only the INFO of the child that receives this command, including after a restart."""
    if not isinstance(sampling, DecodeRequest):
        return sampling or {}
    cap = info.get("decode_cvec")
    enabled = type(cap) is int and cap == 1
    if not enabled:
        reason = "missing" if cap is None else "unsupported"
        logging.getLogger(__name__).warning("event=decode_cvec_fallback reason=%s", reason)
    return {**sampling, "experimental_speed_projection": enabled}
