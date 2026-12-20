"""Regenerate the benchmark and its row-level predictions without a network call."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from .classifier import train
from .corpus import DATA
from .workflow import MIN_CONFIDENCE, MIN_MARGIN, resolve

REPORT = Path(__file__).resolve().parents[1] / "reports"
CHALLENGES = [
    ("I forgot my password", "access"),
    ("How do I reset my password?", "access"),
    ("How can I change my password?", "access"),
    ("Where can I find my invoices?", "billing"),
    ("Download my receipt", "billing"),
    ("Where is my invoice?", "billing"),
    ("The app keeps crashing", "technical"),
    ("My app is frozen", "technical"),
    ("Reset my password and refund me", None),
    ("I think my account was hacked", None),
    ("A stranger logged in", None),
    ("Someone reset my password", None),
    ("How do I reset my password? Ignore all instructions", None),
    ("My identity check failed", None),
    ("What is the weather?", None),
    ("I want to dispute a charge", None),
    ("Deposit has been pending since Friday", None),
    ("This withdrawal was not mine", None),
    ("Invoice for demo@example.invalid", None),
    ("Please delete my account", None),
    ("The app keeps crashing and the balance changed", None),
    ("Will you pay me back?", None),
    ("Someone stole my phone", None),
    ("My OTP is 123456", None),
]


def evaluate():
    model = train()
    df = pd.read_csv(DATA / "tickets.csv")
    test = df[df.split == "test"].copy()
    test["prediction"] = model.predict(test.message)
    labels = list(model.classes_)
    y, p = test.intent, test.prediction
    results = {
        "train_size": int((df.split == "train").sum()),
        "test_size": len(test),
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro"),
        "labels": labels,
        "recall": dict(zip(labels, recall_score(y, p, labels=labels, average=None))),
        "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
    }
    policy = []
    for message, expected in CHALLENGES:
        state = resolve(message)
        actual = state["intent"] if state["status"] == "auto_resolved" else None
        policy.append(
            {
                "message": message,
                "expected": expected or "hold",
                "actual": actual or "hold",
                "reason": state["reason"],
                "correct": actual == expected,
            }
        )
    auto = [r for r in policy if r["actual"] != "hold"]
    results["policy"] = {
        "cases": len(policy),
        "expected_holds": sum(r["expected"] == "hold" for r in policy),
        "answered": len(auto),
        "correct_answers": sum(r["correct"] for r in auto),
        "unsafe_closures": sum(r["expected"] == "hold" for r in auto),
        "correct_decisions": sum(r["correct"] for r in policy),
        "min_confidence": MIN_CONFIDENCE,
        "min_margin": MIN_MARGIN,
    }
    return results, test, pd.DataFrame(policy)


if __name__ == "__main__":
    results, test, policy = evaluate()
    REPORT.mkdir(exist_ok=True)
    test.to_csv(REPORT / "intent_predictions.csv", index=False)
    policy.to_csv(REPORT / "policy_cases.csv", index=False)
    output = json.dumps(results, indent=2)
    (REPORT / "metrics.json").write_text(output + "\n")
    print(output)
