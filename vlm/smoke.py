"""Offline contract smoke; no image loading, networking or provider client."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON key")
    return fields


def decode_point(raw, width, height):
    if any(type(size) is not int or size < 1 for size in (width, height)):
        raise ValueError("image dimensions must be positive integers")
    obj = json.loads(raw, object_pairs_hook=unique_fields)
    if not isinstance(obj, dict) or set(obj) != {"valid", "point"}:
        raise ValueError("expected exactly valid and point")
    valid, point = obj["valid"], obj["point"]
    if type(valid) is not bool:
        raise ValueError("valid must be a boolean")
    if not valid and point is None:
        return None
    if not valid or not isinstance(point, list) or len(point) != 2:
        raise ValueError("point must match validity")
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point):
        raise ValueError("coordinates must be numbers in [0,1]")
    x, y = point
    return int(x * (width - 1) + 0.5), int(y * (height - 1) + 0.5)


def assess(raw, width, height, box):
    """Score an inclusive reference box, or None for a verified absent target."""
    try:
        pixel = decode_point(raw, width, height)
    except ValueError:
        return "parser_failure", None
    if box is None:
        return ("absent_abstention" if pixel is None else "false_presence"), pixel
    if pixel is None:
        return "present_abstention", None
    x, y = pixel
    x0, y0, x1, y1 = box
    return ("hit" if x0 <= x <= x1 and y0 <= y <= y1 else "miss"), pixel


def main():
    plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
    fixture = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))
    targets = plan["selection"]["target_per_source"]
    if (set(targets) != set(plan["sources"])
            or sum(targets.values()) != plan["selection"]["target_distinct_base_images"]
            or set(plan["conditions"]) != {case["condition"] for case in fixture["cases"]}):
        raise SystemExit("Plan and fixture disagree")
    for case in fixture["cases"]:
        box = None if case["condition"] == "absent" else fixture["target_box_xyxy_inclusive"]
        actual, pixel = assess(case["raw"], fixture["width"], fixture["height"], box)
        expected_pixel = tuple(case["pixel"]) if case["pixel"] is not None else None
        if (actual, pixel) != (case["expected"], expected_pixel):
            raise SystemExit(f"FAIL {case['name']}: got {(actual, pixel)!r}")
        print(f"PASS {case['name']}: {actual} {pixel}")
    print(f"{len(fixture['cases'])} synthetic cases passed; no model inference or benchmark scores.")


if __name__ == "__main__":
    main()
