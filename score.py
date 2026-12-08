"""Score model outputs on the held-out test set.

Input: a JSONL file of model outputs, one per line: {"id": 0, "output": "<model text>"}
       (ids match test_prompts.jsonl). Collect outputs from the base model and from the
       fine-tuned model, then score both and compare.

Run:  python score.py base_outputs.jsonl
      python score.py finetuned_outputs.jsonl

Metrics:
  valid_json     - share of outputs that parse as a JSON object
  exact_match    - share where every field matches the expected answer
  field accuracy - per-field share of correct values (title, date, start_time, ...)
"""

import json
import re
import sys

FIELDS = ["title", "date", "start_time", "duration_minutes", "location", "attendees"]


def parse(text):
    """Return the first JSON object found in the text, or None.

    Handles replies with extra text before or after the JSON (for example "Sure! {...}"
    or a model that keeps generating after the closing brace).
    """
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def norm(field, value):
    if field == "attendees":
        if isinstance(value, list):
            return sorted(str(v).strip().lower() for v in value)
        return value
    if isinstance(value, str):
        return value.strip().lower()
    return value


def main(path):
    expected = [json.loads(l)["completion"] for l in open("test.jsonl")]
    expected = [json.loads(c) for c in expected]
    outputs = {}
    for line in open(path):
        row = json.loads(line)
        outputs[int(row["id"])] = row.get("output", "")

    n = len(expected)
    valid = exact = 0
    field_hits = {f: 0 for f in FIELDS}
    for i, exp in enumerate(expected):
        got = parse(outputs.get(i, ""))
        if got is None:
            continue
        valid += 1
        all_ok = True
        for f in FIELDS:
            ok = norm(f, got.get(f)) == norm(f, exp[f])
            field_hits[f] += ok
            all_ok &= ok
        exact += all_ok

    print(f"File: {path}  ({len(outputs)} outputs, {n} test examples)")
    print(f"  valid_json:  {valid / n:6.1%}")
    print(f"  exact_match: {exact / n:6.1%}")
    for f in FIELDS:
        print(f"  {f:<17}{field_hits[f] / n:6.1%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python score.py outputs.jsonl")
    main(sys.argv[1])
