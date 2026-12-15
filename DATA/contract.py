import json
import math


CONTRACT = {
    "reasoning": {"type": "string", "description": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},
}


def clean_for_prompt(text):
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    parts = [
        "Write only valid JSON following this contract.",
        "CONTRACT: " + json.dumps(CONTRACT, sort_keys=True),
    ]
    if feedback:
        parts.append(feedback)
    parts.append("MESSAGE: " + clean_for_prompt(text))
    return "\n".join(parts)


def _reject_constant(value):
    raise ValueError("Invalid JSON constant: %s" % value)


def parse(raw):
    try:
        result = json.loads(raw, parse_constant=_reject_constant)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse: response is not valid JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")
    return result


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        kind = rule["type"]
        allowed_types = kind if isinstance(kind, list) else [kind]
        valid_type = False
        for allowed_type in allowed_types:
            if allowed_type == "string" and isinstance(value, str):
                valid_type = True
            elif allowed_type == "null" and value is None:
                valid_type = True
            elif allowed_type == "boolean" and isinstance(value, bool):
                valid_type = True
            elif allowed_type == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                valid_type = math.isfinite(value)
        if not valid_type:
            problems.append("wrong type for %s" % key)
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("invalid value for %s" % key)
    extra_keys = sorted(set(result) - set(CONTRACT))
    if extra_keys:
        problems.append("unexpected keys: %s" % ", ".join(extra_keys))
    return problems
