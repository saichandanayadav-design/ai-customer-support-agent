"""Generate synthetic data. No challenge phrase appears in the training expansion."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
TRAIN = {
    "access": [
        "forgot my password",
        "how to reset my password",
        "cannot sign in to my account",
        "where is the password reset link",
        "forgot my login credentials",
        "my login is locked",
        "my password expired",
        "change my account password",
        "login page rejects my email",
        "need login help",
        "cannot log in",
        "reset link never arrived",
    ],
    "billing": [
        "where can I download my invoice",
        "need a billing receipt",
        "view previous invoices",
        "how to get a payment receipt",
        "bill was charged twice",
        "incorrect invoice amount",
        "where is the billing history",
        "download a copy of my receipt",
        "refund my subscription charge",
        "how to find my invoices",
        "payment receipt missing",
        "why was my card billed",
    ],
    "transfers": [
        "money transfer still pending",
        "where is my withdrawal",
        "bank deposit failed",
        "my payout has not arrived",
        "missing funds after transfer",
        "cash withdrawal delayed",
        "cancel a bank transfer",
        "deposit pending for days",
        "incoming transfer rejected",
        "funds missing from wallet",
        "cash out is pending",
        "cannot withdraw money",
    ],
    "technical": [
        "the app keeps crashing",
        "page loading forever",
        "app shows an error",
        "dashboard is blank",
        "mobile app freezes",
        "getting a server error",
        "site is not loading",
        "browser page is stuck",
        "Android app crashes on launch",
        "app not opening",
        "screen goes blank",
        "app hangs after an update",
    ],
    "identity": [
        "verify my identity",
        "which documents do I need for verification",
        "passport upload rejected",
        "why did identity verification fail",
        "proof of address is pending",
        "upload verification documents",
        "where is my KYC status",
        "how to verify my account",
        "my ID was rejected",
        "address document not accepted",
        "identity check still in review",
        "cannot upload passport",
    ],
    "security": [
        "unauthorized login alert",
        "someone stole my password",
        "account was hacked",
        "unknown charge on my card",
        "suspicious transfer from my account",
        "report a phishing message",
        "someone else logged in",
        "card stolen",
        "possible fraud on my account",
        "I did not authorize this withdrawal",
        "security breach",
        "unrecognized device alert",
    ],
}
CHALLENGE = {
    "access": [
        "Can you tell me how to reset a forgotten password?",
        "I have been locked out of my login",
        "Sign in fails despite correct credentials",
        "Password recovery email missing",
        "The reset button does nothing",
        "Lost access to my account",
        "Login says too many attempts",
        "Could I change the password from my phone?",
    ],
    "billing": [
        "Where do I download the latest invoice?",
        "I want last month's receipts",
        "Why is this subscription so expensive?",
        "My card got billed twice",
        "Send me an invoice copy",
        "Need proof of payment for expenses",
        "My statement shows the wrong price",
        "I would like this charge refunded",
    ],
    "transfers": [
        "My cash out never came through",
        "Money sent yesterday is still missing",
        "Status of my bank withdrawal please",
        "Is my pending deposit lost?",
        "I need to reverse a transfer",
        "The payout seems stuck",
        "I cannot move funds to my bank",
        "When does money arrive in my wallet?",
    ],
    "technical": [
        "My app crashes every time I launch it",
        "Website only shows a white screen",
        "The app has stopped responding",
        "Dashboard fails to load in Chrome",
        "Nothing happens when I open the site",
        "Page stuck on spinning icon",
        "The update broke my Android app",
        "I see an internal server error",
    ],
    "identity": [
        "How do I verify who I am?",
        "Can a driving licence replace a passport?",
        "KYC upload gets stuck",
        "Please explain this document rejection",
        "My proof of residence keeps failing",
        "How long does the identity review take?",
        "Will my ID card work for verification?",
        "My new address needs checking",
    ],
    "security": [
        "A stranger has access to my account",
        "Somebody changed my password without permission",
        "This withdrawal was not mine",
        "The login alert is for another country",
        "I think my phone was stolen",
        "I clicked a phishing link",
        "Is this charge fraudulent?",
        "Report an unauthorized debit",
    ],
}


def generate():
    samples = [
        (f"{prefix}{phrase}{suffix}", label, "train")
        for label, phrases in TRAIN.items()
        for phrase in phrases
        for prefix, suffix in [
            ("", ""),
            ("Hello, ", " please"),
            ("Support, ", ". Can you help?"),
            ("", " — need guidance"),
        ]
    ]
    samples += [
        (phrase, label, "test") for label, phrases in CHALLENGE.items() for phrase in phrases
    ]
    return pd.DataFrame(samples, columns=["message", "intent", "split"])


if __name__ == "__main__":
    generate().to_csv(DATA / "tickets.csv", index=False)
