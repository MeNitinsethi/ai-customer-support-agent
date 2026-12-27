"""Evaluate the support agent on held-out synthetic tickets.

Writes outputs/metrics.json. Run: python3 src/evaluate.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from support_agent import FAQRetriever, NaiveBayesIntentClassifier, SupportAgent
from synthetic import (ESCALATION_PROBES, FAQ_PROBES, INTENTS,
                       generate_test, generate_train)


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall)
                      if precision + recall else 0.0)
    return sum(scores) / len(scores)


def main() -> dict:
    train = generate_train()
    test = generate_test()
    clf = NaiveBayesIntentClassifier().fit(
        [r["text"] for r in train], [r["intent"] for r in train])
    agent = SupportAgent(clf)

    y_true = [r["intent"] for r in test]
    y_pred = [clf.predict(r["text"])[0] for r in test]
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(test)
    per_intent = {
        label: round(
            sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
            / max(sum(1 for t in y_true if t == label), 1), 3)
        for label in INTENTS
    }
    confusion = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)

    retriever = FAQRetriever()
    faq_hits = sum(1 for q, expected in FAQ_PROBES
                   if retriever.search(q, top_k=1)[0][0].faq_id == expected)

    esc_tp = esc_fp = esc_fn = 0
    for message, prior, should in ESCALATION_PROBES:
        escalated = agent.handle(message, prior_contacts=prior).action == "escalate"
        esc_tp += escalated and should
        esc_fp += escalated and not should
        esc_fn += (not escalated) and should
    esc_precision = esc_tp / (esc_tp + esc_fp) if esc_tp + esc_fp else 0.0
    esc_recall = esc_tp / (esc_tp + esc_fn) if esc_tp + esc_fn else 0.0

    # Auto-resolution on the held-out set: answered without escalation,
    # and the predicted intent was correct.
    resolved = correct_resolved = 0
    for row in test:
        result = agent.handle(row["text"])
        if result.action == "answer":
            resolved += 1
            correct_resolved += result.intent == row["intent"]

    metrics = {
        "train_tickets": len(train),
        "test_tickets": len(test),
        "test_note": "Held-out phrasings disjoint from training templates.",
        "intent_accuracy": round(accuracy, 3),
        "intent_macro_f1": round(macro_f1(y_true, y_pred, INTENTS), 3),
        "per_intent_accuracy": per_intent,
        "top_confusions": [
            {"true": t, "predicted": p, "count": c}
            for (t, p), c in confusion.most_common(5)
        ],
        "faq_retrieval_top1": f"{faq_hits}/{len(FAQ_PROBES)}",
        "escalation_precision": round(esc_precision, 3),
        "escalation_recall": round(esc_recall, 3),
        "auto_resolution_rate": round(resolved / len(test), 3),
        "auto_resolved_intent_correct_rate": (
            round(correct_resolved / resolved, 3) if resolved else None),
        "honest_limits": [
            "Synthetic templates share vocabulary with training data; real "
            "tickets will score lower.",
            "Naive Bayes confidence is poorly calibrated; thresholds were "
            "chosen on synthetic probes, not production traffic.",
            "FAQ answers are invented for this demo; no real policy, "
            "account lookup, or order system is connected.",
            "Escalation rules are keyword based and will miss paraphrased "
            "anger or sensitive topics.",
        ],
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "outputs", "metrics.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
