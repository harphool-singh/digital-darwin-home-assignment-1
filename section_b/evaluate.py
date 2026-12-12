"""Score raw model responses against labeled JSONL without repairing predictions."""

import argparse
import json
import math
from pathlib import Path

from predict import INTENTS, SENTIMENTS

TEXT_FIELDS = ("order_id", "product_name", "city")
FIELDS = ("intent", "sentiment", *TEXT_FIELDS, "amount_inr")


def reject_constant(value):
    raise ValueError(value)


def valid_schema(obj):
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return False
    amount = obj["amount_inr"]
    return (
        obj["intent"] in INTENTS and obj["sentiment"] in SENTIMENTS
        and all(obj[k] is None or isinstance(obj[k], str) for k in TEXT_FIELDS)
        and (amount is None or type(amount) is int
             or (type(amount) is float and math.isfinite(amount)))
    )


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def score(test_path, raw_path):
    count = parsed = schemas = exact = 0
    hits = predicted = expected = 0
    for row, response in zip(records(test_path), records(raw_path), strict=True):
        count += 1
        if row["id"] != response["id"]:
            raise ValueError(f"IDs differ at row {count} in {raw_path}")
        gold = row["output"]
        if not valid_schema(gold):
            raise ValueError(f"Invalid reference at row {count}")
        try:
            obj = json.loads(response["raw"], parse_constant=reject_constant)
            parsed += 1
        except ValueError:
            obj = None
        if valid_schema(obj):
            schemas += 1
            exact += obj == gold
        for key in FIELDS:
            value = obj.get(key) if isinstance(obj, dict) else None
            expected += gold[key] is not None
            predicted += value is not None
            hits += gold[key] is not None and not isinstance(value, bool) and value == gold[key]
    if count == 0:
        raise ValueError("The evaluation set is empty.")
    return {
        "valid_json": parsed / count,
        "valid_schema": schemas / count,
        "field_f1": 2 * hits / (predicted + expected),
        "exact_match": exact / count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("responses", type=Path, nargs="+", help="Raw JSONL files in test order")
    args = parser.parse_args()
    for path in args.responses:
        print(path, json.dumps(score(args.test, path), indent=2))
