"""Part E1: the extraction contract, defined once and used twice (to write the prompt and to check the reply)."""
import json

# The single definition. The prompt text and the checker below are both generated from this dictionary.
CONTRACT = {
    "reasoning":        {"type": "string",  "nullable": False, "note": "one sentence"},
    "customer_name":    {"type": "string",  "nullable": True},
    "product":          {"type": "string",  "nullable": True},
    "issue_type":       {"type": "string",  "nullable": False, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency":          {"type": "string",  "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr":       {"type": "number",  "nullable": True, "note": "a boolean is not a number"},
}


def _describe(rule):
    """One readable line per key, built from the contract entry."""
    if "allowed" in rule:
        text = "one of " + ", ".join(rule["allowed"])
    else:
        text = rule["type"] + (" or null" if rule["nullable"] else "")
    if "note" in rule:
        text += " (" + rule["note"] + ")"
    return text


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_text = json.dumps({key: _describe(rule) for key, rule in CONTRACT.items()}, indent=1)
    lines = ["Write only valid JSON following this contract.", contract_text]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)          # must stay the last line
    return "\n".join(lines)


def parse(raw):
    """Strict: json.loads or nothing. No repairing, so a code-fenced reply fails here."""
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("not valid JSON: %s" % exc) from None
    if not isinstance(value, dict):
        raise ValueError("JSON is not an object")
    return value


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise KeyError(kind)


def check(result):
    """Return the list of problems; an empty list means the reply honours the contract."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
        elif not _type_ok(value, rule["type"]):
            problems.append("%s must be %s, got %r" % (key, _describe(rule), value))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s, got %r" % (key, ", ".join(rule["allowed"]), value))
    for key in result:
        if key not in CONTRACT:
            problems.append("unexpected key %s" % key)
    return problems
