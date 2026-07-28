"""
Evaluation metrics: Precision, Recall, F1, and Character Error Rate (CER).
"""

from __future__ import annotations

from typing import Iterable


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def token_f1(
    predicted_tokens: list[str],
    gold_tokens: list[str],
) -> dict[str, float]:
    """
    Compute token-level precision, recall, and F1.

    Uses exact string match on token boundaries (order-sensitive alignment
    via positional zip — suitable for segmentation evaluation).
    """
    pred_set = list(predicted_tokens)
    gold_set = list(gold_tokens)

    # Positional exact-match counts (segmentation boundary accuracy)
    matches = sum(1 for p, g in zip(pred_set, gold_set) if p == g)
    precision = _safe_div(matches, len(pred_set))
    recall = _safe_div(matches, len(gold_set))

    # Multiset overlap for bag-of-tokens view
    from collections import Counter

    pred_c = Counter(pred_set)
    gold_c = Counter(gold_set)
    overlap = sum((pred_c & gold_c).values())
    bag_precision = _safe_div(overlap, len(pred_set))
    bag_recall = _safe_div(overlap, len(gold_set))
    bag_f1 = _safe_div(2 * bag_precision * bag_recall, bag_precision + bag_recall)

    pos_f1 = _safe_div(2 * precision * recall, precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": pos_f1,
        "bag_precision": bag_precision,
        "bag_recall": bag_recall,
        "bag_f1": bag_f1,
        "exact_token_matches": float(matches),
    }


def tag_f1(
    predicted_tags: list[str],
    gold_tags: list[str],
) -> dict[str, float]:
    """Character-level BMES tag accuracy and micro-F1."""
    if len(predicted_tags) != len(gold_tags):
        min_len = min(len(predicted_tags), len(gold_tags))
        predicted_tags = predicted_tags[:min_len]
        gold_tags = gold_tags[:min_len]

    correct = sum(1 for p, g in zip(predicted_tags, gold_tags) if p == g)
    accuracy = _safe_div(correct, len(gold_tags))

    labels = sorted(set(gold_tags) | set(predicted_tags))
    f1_scores: list[float] = []
    for label in labels:
        tp = sum(1 for p, g in zip(predicted_tags, gold_tags) if p == g == label)
        fp = sum(1 for p, g in zip(predicted_tags, gold_tags) if p == label and g != label)
        fn = sum(1 for p, g in zip(predicted_tags, gold_tags) if p != label and g == label)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1_scores.append(_safe_div(2 * prec * rec, prec + rec))

    return {
        "tag_accuracy": accuracy,
        "tag_micro_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
    }


def character_error_rate(
    predicted: str,
    gold: str,
) -> float:
    """
    Character Error Rate (CER) via Levenshtein distance / len(gold).

    Lower is better; 0.0 is perfect.
    """
    if not gold:
        return 0.0 if not predicted else 1.0

    prev = list(range(len(gold) + 1))
    for i, pc in enumerate(predicted, start=1):
        curr = [i]
        for j, gc in enumerate(gold, start=1):
            cost = 0 if pc == gc else 1
            curr.append(
                min(
                    prev[j] + 1,
                    curr[j - 1] + 1,
                    prev[j - 1] + cost,
                )
            )
        prev = curr
    return prev[-1] / len(gold)


def compute_segmentation_metrics(
    predicted_tokens: list[str],
    gold_tokens: list[str],
    *,
    predicted_tags: list[str] | None = None,
    gold_tags: list[str] | None = None,
    predicted_unspaced: str | None = None,
    gold_unspaced: str | None = None,
) -> dict[str, float]:
    """Aggregate segmentation evaluation report."""
    metrics = token_f1(predicted_tokens, gold_tokens)

    if predicted_tags and gold_tags:
        metrics.update(tag_f1(predicted_tags, gold_tags))

    if predicted_unspaced is not None and gold_unspaced is not None:
        metrics["cer"] = character_error_rate(predicted_unspaced, gold_unspaced)

    return metrics
