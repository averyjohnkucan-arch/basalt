"""Resolve an optional effort alias before the template sees the request."""

def resolve_vector_effort(req: dict, available: bool) -> dict:
    # Never update shared sampling defaults, the caller's history or a nested request dict.
    nested = req.get("reasoning")
    effort = req.get("reasoning_effort")
    if effort is None and isinstance(nested, dict):
        effort = nested.get("effort")
    if not isinstance(effort, str) or effort.strip().lower() != "refusal":
        if available and "experimental_speed_projection" not in req:
            return {**req, "experimental_speed_projection": False}
        return req
    out = {**req, "reasoning_effort": "high", "experimental_speed_projection": available}
    if isinstance(nested, dict):
        out["reasoning"] = {**nested, "effort": "high"}
    return out
