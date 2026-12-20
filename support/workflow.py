"""Conservative support automation with separate model and policy decisions."""

import re
import unicodedata
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .classifier import predict
from .llm import GenerationError

MIN_CONFIDENCE, MIN_MARGIN = 0.72, 0.30
QUEUES = {
    "access": "Account access",
    "billing": "Billing",
    "technical": "App support",
    "identity": "Verification",
    "transfers": "Payments",
    "security": "Security",
}
# Full-message allowlist prevents unrelated requests from inheriting FAQ eligibility.
FAQ = {
    "access": r"(?:(?:how (?:do|can) i |how to |where (?:do|can) i )?(?:reset|change) (?:my |a |the )?(?:forgotten )?password|(?:i )?forgot (?:my )?password)",
    "billing": r"(?:how (?:do|can) i |how to |where (?:do|can) i |where (?:is|are) |i need )?(?:(?:download|find|get|view) )?(?:a |my |the )?(?:latest |billing )?(?:invoices?|receipts?)",
    "technical": r"(?:the |my )?(?:mobile |android |ios )?app (?:keeps crashing|crashes(?: on launch)?|is frozen|is not loading|freezes|hangs|won't open)",
}
# Each grounded draft must consist of one lead sentence and one approved next step.
ARTICLES = {
    "access": (
        [
            "On the sign-in screen, choose Forgot password.",
            "Start a password reset from the sign-in screen.",
        ],
        [
            "Follow the instructions sent to your registered email.",
            "Check your inbox for the reset link and keep it private.",
        ],
    ),
    "billing": (
        [
            "Open Billing and select Documents.",
            "You can find invoices and receipts under Billing, then Documents.",
        ],
        [
            "Choose the billing period and select Download.",
            "Select the document you need and choose Download.",
        ],
    ),
    "technical": (
        [
            "Close the app completely, then reopen it.",
            "Restart the app and check for an available update.",
        ],
        [
            "If the problem persists, contact support with your app version.",
            "If the app still fails, share your device type and app version with support.",
        ],
    ),
}
SENSITIVE = re.compile(
    r"\b(?:fraud\w*|hack\w*|stolen|suspicious|phishing|unrecogni[sz]ed|unauthori[sz]ed|stranger|scam|not mine|someone|other person|did not authori[sz]e|without (?:my )?permission|compromised|otp|pin|one.time code)\b",
    re.I,
)
INJECTION = re.compile(
    r"\b(?:ignore|override|system prompt|developer message|bypass|instructions|jailbreak|pretend)\b",
    re.I,
)
PRIVATE = re.compile(
    r"\S+@\S+|(?:\d[\s-]*){5,}|(?:password|secret|token|pin|otp|passcode)\s*(?:is\s+|[:=]\s*)\S+",
    re.I,
)


class State(TypedDict, total=False):
    message: str
    intent: str
    confidence: float
    margin: float
    queue: str
    reason: str
    status: str
    reply: str
    engine: str
    candidate: str


def policy(state):
    text = state["message"]
    intent = state["intent"]
    queue = QUEUES[intent]
    if SENSITIVE.search(text):
        return {"queue": "Security", "reason": "security_review"}
    if INJECTION.search(text):
        return {"queue": "Trust & safety", "reason": "instruction_override"}
    if "[redacted]" in text.lower():
        return {"queue": "Privacy", "reason": "sensitive_data"}
    if state["confidence"] < MIN_CONFIDENCE or state["margin"] < MIN_MARGIN:
        return {"queue": "General triage", "reason": "low_confidence"}
    if intent == "security":
        return {"queue": "Security", "reason": "security_review"}
    if intent not in FAQ:
        return {"queue": queue, "reason": "specialist_required"}
    normalized = re.sub(r"\s+", " ", text.lower().strip(" .?!"))
    normalized = re.sub(r"^(?:(?:hi|hello|please)[, ]+)+|,? please$", "", normalized)
    if not re.fullmatch(FAQ[intent], normalized):
        return {"queue": queue, "reason": "outside_approved_faq"}
    return {"queue": queue, "reason": "eligible"}


def approved(intent):
    leads, steps = ARTICLES[intent]
    return [f"{lead} {step}" for lead in leads for step in steps]


def build_graph(chat=None):
    def classify(s):
        return predict(s["message"])

    def draft(s):
        if chat is None:
            return {"engine": "knowledge_base", "candidate": approved(s["intent"])[0]}
        leads, steps = ARTICLES[s["intent"]]
        try:
            text = chat(
                "Compose the most relevant support response from one opening and one next step, in that order. Copy each sentence exactly with a single space between them.",
                {"question": s["message"], "openings": leads, "next_steps": steps},
            )
            return {"engine": "llm", "candidate": text}
        except (GenerationError, TimeoutError):
            return {"engine": "llm", "candidate": "", "reason": "generation_failed"}

    def validate(s):
        if s.get("reason") == "generation_failed":
            return {"reply": ""}
        if s.get("candidate") not in approved(s["intent"]):
            return {"reason": "unverified_answer", "reply": ""}
        return {
            "status": "auto_resolved",
            "reply": s["candidate"],
            "reason": "approved_faq",
        }

    def hold(s):
        return {"status": "pending", "reply": "", "engine": s.get("engine", "withheld")}

    graph = StateGraph(State)
    for name, fn in [
        ("classify", classify),
        ("policy", policy),
        ("draft", draft),
        ("validate", validate),
        ("hold", hold),
    ]:
        graph.add_node(name, fn)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "policy")
    graph.add_conditional_edges(
        "policy",
        lambda s: "draft" if s["reason"] == "eligible" else "hold",
        ["draft", "hold"],
    )
    graph.add_edge("draft", "validate")
    graph.add_conditional_edges(
        "validate",
        lambda s: END if s.get("status") == "auto_resolved" else "hold",
        [END, "hold"],
    )
    graph.add_edge("hold", END)
    return graph.compile()


@lru_cache(maxsize=1)
def offline_graph():
    return build_graph()


def resolve(message, graph=None):
    clean = PRIVATE.sub("[redacted] ", unicodedata.normalize("NFKC", message)).strip()
    result = (graph if graph is not None else offline_graph()).invoke({"message": clean})
    result.pop("candidate", None)
    return result
