SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


MISSING = {"", "NA", "null", "None"}


def is_missing(value):
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text in MISSING


def safe_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return None


def validate_record(record, schema):
    violations = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        if rules["type"] == "int":
            converted = safe_int(value)
            if converted is None:
                violations.append((field, "type"))
                continue
        elif rules["type"] == "float":
            converted = safe_float(value)
            if converted is None:
                violations.append((field, "type"))
                continue
        else:
            converted = str(value).strip()

        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            violations.append((field, "allowed"))
    return violations
