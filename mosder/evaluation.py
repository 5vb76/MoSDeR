"""Mixed-QA readout and fixed-denominator accuracy aggregation."""

from collections import defaultdict
from mosder.models.contract import STATE_FACTORS


def qa_answer(predicted_state, question):
    """Read only the predicted state and question; never consult a GT label."""
    if predicted_state not in STATE_FACTORS:
        return None
    kind = question["type"]
    if kind in ("camera", "object"):
        bit = STATE_FACTORS[predicted_state][0 if kind == "camera" else 1]
        moving = question.get("ask_moving", True)
        if type(moving) is not bool:
            raise ValueError("ask_moving must be boolean")
        return "yes" if bit == moving else "no"
    if kind == "joint":
        options = question["options"]
        if len(options) != 4 or set(options.values()) != set(STATE_FACTORS):
            raise ValueError("joint options must contain all four states once")
        return next(
            letter for letter, state in options.items() if state == predicted_state
        )
    raise ValueError(f"unknown QA type: {kind}")


def summarize(records):
    groups = {k: defaultdict(list) for k in ("source", "state", "question_type")}
    overall = []
    for row in records:
        correct = bool(row["correct"])
        overall.append(correct)
        for key in groups:
            groups[key][row[key]].append(correct)

    def stat(values):
        return {
            "n": len(values),
            "correct": sum(values),
            "accuracy": 100 * sum(values) / len(values) if values else None,
        }

    result = {"overall": stat(overall)}
    result.update(
        {
            key: {group: stat(values) for group, values in grouped.items()}
            for key, grouped in groups.items()
        }
    )
    sources = result["source"].values()
    result["source_macro_accuracy"] = (
        sum(s["accuracy"] for s in sources) / len(sources) if sources else None
    )
    result["parse_failures"] = sum(r["predicted_state"] is None for r in records)
    result["protocol"] = "four_fields_to_mixed_qa"
    return result
