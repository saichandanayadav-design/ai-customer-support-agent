# Support agent design

## Contract

Given a synthetic English ticket, classify its intent, assign a queue, record a reason and either answer from approved content or send it to a reviewer. Only explicitly covered FAQs may close automatically. A reviewer can resolve a pending ticket once. The API and dashboard expose totals, queue mix and resolution paths. No account actions or outbound messaging are performed.

## Build order and boundaries

1. Generate a labeled CSV with separate author-written training and challenge phrases. Train TF-IDF plus logistic regression in memory. Keep the saved examples readable and the model reproducible.
2. Route in a LangGraph state machine. Hold back ambiguous intents, requests for protected actions, sensitive input and unsupported topics before generation. Constrain the model to approved text and validate independently.
3. Persist decisions and the review event in a small SQL store. Use FastAPI as the only writer and Streamlit as a client. PostgreSQL runs in Compose. SQLite supports a quick local trial.
4. Exercise individual nodes, the real graph, HTTP endpoints, database transactions and dashboard. Recompute metrics and check the deployment files before release.

## Checks decided before evaluation

Report top-1 accuracy, per-class recall, macro F1 and a confusion matrix on unseen phrases. Evaluate automation separately from ML by measuring coverage and correctness on a policy challenge set. All designated high-risk cases must be held, valid FAQs must have a working automatic path, and invalid or unavailable LLM output must never close a ticket. Do not use this small benchmark to infer real customer outcomes.
