"""Parsing used by the original strict and secondary analyses."""

import json


def parse(response):
    if response["error"]:
        return None
    try:
        obj = json.loads(response["raw"])
        if isinstance(obj, dict):
            json.dumps(obj, allow_nan=False)
            return obj
    except (ValueError, RecursionError):
        pass


def secondary(text):
    # Secondary analysis only.
    # The original response and strict decision remain unchanged.

    if text is None:
        return None

    # Remove unnecessary whitespace around the response.
    text = text.strip()

    # Remove an enclosing Markdown code block when present.
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()

    # Locate the beginning of the proposed JSON object.
    start = text.find("{")

    # Reject responses without a JSON object or ambiguous wrappers.
    if start < 0 or any(c in text[:start] for c in "[]}`"):
        return None

    # Reuse our existing JSON parser on the extracted object.
    # Malformed JSON and multiple objects will still fail.
    return parse({"raw": text[start:], "error": ""})
