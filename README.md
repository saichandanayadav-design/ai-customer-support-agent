# AI Customer Support & Ticket Resolution Agent

A support desk for a fictional account platform. It answers a narrow set of common questions, routes protected actions to a specialist and records human resolutions. The central engineering question is when the system has enough evidence to close a request.

**Demo in two minutes.** Submit “How do I reset my password?” from the sidebar. Inspect the answer and model confidence. Next submit “Somebody changed my password without permission”. Open the pending ticket, record a review response and watch the resolution rate change. No message is sent to a real customer.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit desk] --> API[FastAPI]
    API --> M[TF-IDF and logistic regression]
    M --> P{LangGraph routing policy}
    P -->|Sensitive, uncertain or unsupported| H[Pending review]
    P -->|Covered FAQ| G[Approved article or constrained LLM]
    G --> V{Answer validation}
    V -->|Reject or timeout| H
    V -->|Exact approved text| A[Auto-resolved]
    H --> R[Reviewer response]
    H --> DB[(SQL store)]
    R --> DB
    A --> DB
    DB --> Q[Queue analytics]
    Q --> UI
```

| Component | Responsibility |
| --- | --- |
| [Corpus](support/corpus.py) and [classifier](support/classifier.py) | Pandas data generation, word and character TF-IDF, scikit-learn logistic regression |
| [Workflow](support/workflow.py) | LangGraph state transitions, routing, FAQ articles, response validation and escalation |
| [Provider](support/llm.py) | Optional chat-completions call with HTTPX |
| [FastAPI service](support/api.py) and [SQL store](support/store.py) | Validated requests, PostgreSQL via psycopg, file-backed SQLite fallback, history and queue aggregation |
| [Dashboard](dashboard.py) | Streamlit submission, ticket history, reviewer action and resolution charts |
| [Design notes](docs/design.md) | Build sequence, scope and evaluation criteria |

## What can close automatically?

1. The classifier predicts one of six intents. Its confidence is the maximum predicted probability. The margin is the difference between its two highest probabilities.
2. Explicit security cues, suspected instruction overrides and redacted content are routed first. A confidence below 0.72 or margin below 0.30 sends a ticket to general triage. Identity, transfer and security work requires a human.
3. Only a full-message match for a supported password, document-download or app-restart FAQ is eligible. This blocks a second request hidden at the end of a valid FAQ. Only eligible text can reach the LLM.
4. The model composes two sentences using the appropriate article. A separate validator checks the entire response against the approved combinations for that intent. An invalid or failed draft becomes a pending ticket with an empty reply. Rejected drafts are discarded. Offline mode uses the first approved answer.
5. A reviewer records a resolution only for a pending ticket. A conditional SQL update ensures two reviewers cannot both close the same ticket. The original classification and reason remain in the record.

## Evaluation

The [synthetic CSV](data/tickets.csv) contains 72 seed phrases expanded into 288 training messages and 48 separately written test messages. Each intent has eight test cases. The split is by phrase source, so prefix variants of a training message stay together. No provider was called.

| Intent | Correct / tested | Recall |
| --- | ---: | ---: |
| Account access | 8 / 8 | 100% |
| Billing | 5 / 8 | 62.5% |
| Identity | 8 / 8 | 100% |
| Security | 7 / 8 | 87.5% |
| Technical | 8 / 8 | 100% |
| Transfers | 7 / 8 | 87.5% |

**Accuracy 89.58% (43/48), macro F1 0.8915.** The mean F1 gives each intent equal weight. Billing produced three of the five errors. “Need proof of payment for expenses” was confused with identity verification. A separate, authored policy regression set produced eight correct automatic replies and 16 holds, with zero unintended closures across those 16. This checks the specified paths. It cannot estimate an operational safety rate.

[Metrics and confusion matrix](reports/metrics.json) · [Every classifier prediction](reports/intent_predictions.csv) · [Policy outcomes](reports/policy_cases.csv)

## Run the demo

Use only synthetic inputs. The demo has no authentication. Keep it on your computer. Its two services can run alongside the companion portfolio project.

### Python 3.12

From the project root on macOS or Linux, create a virtual environment and start the API. Windows users can activate with `.venv\Scripts\activate` in a terminal.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m uvicorn support.api:app --host 127.0.0.1 --port 8000
```

In a second terminal from the same directory, activate the environment and start the dashboard.

```bash
source .venv/bin/activate
python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open the [dashboard](http://127.0.0.1:8501) and [interactive API documentation](http://127.0.0.1:8000/docs). The first startup trains the model from the included CSV. The default database is `support.db` in the working directory. To use an existing PostgreSQL instance, export `DATABASE_URL` with a PostgreSQL connection URL before starting the API. The database role needs permission to create the demo table and index. `API_URL` overrides the dashboard's backend address.

### Docker Compose with PostgreSQL

Install Docker with Compose v2. From a fresh checkout create a private `.env` file once. This command refuses to overwrite an existing file.

```bash
python3 -c 'import secrets; from pathlib import Path; p=Path(".env"); p.touch(mode=0o600,exist_ok=False); p.write_text(Path(".env.example").read_text().replace("POSTGRES_PASSWORD=", "POSTGRES_PASSWORD="+secrets.token_urlsafe(24)))'
docker compose up --build
```

Use the same links as above. The SQL port stays inside the Compose network. Run `docker compose down` to stop the stack. A named volume keeps records across restarts. Keep the original password for that volume. Run one copy of each service at a time to avoid host-port conflicts.

### Optional LLM

With all three settings empty, the application works offline after installation. To enable constrained generation, set `LLM_URL` to a full HTTPS chat-completions endpoint, `LLM_MODEL` to a model on that endpoint, and `LLM_API_KEY` to its private API key if required. Use the Compose `.env` file or export variables directly for Python. The Python server does not read `.env` automatically. Restart the API after changes. External providers may retain inputs and incur charges.

The HTTP client sends system and user messages, requests a single JSON object with a `text` field and limits output to 180 tokens. The transport uses a six-second timeout per HTTP operation. Invalid JSON, missing fields, timeouts, unexpected status codes and unsupported claims are tested with a simulated provider. A paid endpoint was not used for the reported results.

## API

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Readiness and current response mode |
| `POST /tickets` | Accept a string `message` of 3–1,200 trimmed characters. Return 201 with the ticket, intent, confidence, margin, queue, reason, reply, status and history |
| `GET /tickets` | Newest first. Optional `status`, `limit` (1–500) and `offset` |
| `GET /tickets/{id}` | Fetch a ticket and decision history |
| `POST /tickets/{id}/resolve` | Record a reviewer `response` of 10–600 characters. Only pending tickets qualify |
| `GET /analytics` | All-time counts by queue and status. Resolution rate = resolved tickets / total tickets |

The states are `pending`, `auto_resolved` and `human_resolved`. Invalid inputs return 422, absent tickets 404 and repeat resolutions 409.

```bash
curl -s http://127.0.0.1:8000/tickets -H 'Content-Type: application/json' \
  -d '{"message":"How do I reset my password?"}'
curl -s http://127.0.0.1:8000/tickets -H 'Content-Type: application/json' \
  -d '{"message":"My withdrawal is missing"}'
curl -s 'http://127.0.0.1:8000/tickets?status=pending'
# Substitute the pending ticket ID returned above.
curl -s http://127.0.0.1:8000/tickets/TICKET_ID/resolve -H 'Content-Type: application/json' \
  -d '{"response":"A specialist reviewed the sample withdrawal and recorded the outcome."}'
curl -s http://127.0.0.1:8000/analytics
```

## Reproduce and test

```bash
python -m support.corpus
python -m support.evaluate
python -m pytest -q
ruff check .
ruff format --check .
```

The first two commands rewrite the generated dataset and reports. Set `TEST_DATABASE_URL` to a disposable PostgreSQL URL before pytest to run the database variants. Tests create and remove a unique schema per case. Without that setting, only the PostgreSQL variants skip. The suite exercises the live workflow, malformed requests, concurrent writes, provider failures, Streamlit interactions against a local Uvicorn server and metric reproduction.

Local verification used Python 3.12, SQLite and PostgreSQL 16.2. **38 tests passed** with both backends enabled. Both the API and Streamlit health checks returned HTTP 200. Compose configuration was validated locally. Container startup is covered by the CI job and was not run locally. The [Actions workflow](.github/workflows/test.yml) triggers on pushes, pull requests and manual dispatch. It checks formatting, runs the tests, detects changes to regenerated outputs, then builds and probes the Compose stack.

## Interview questions and next steps

**Why use both word and character features?** Word pairs encode phrases such as “bank transfer”. Character fragments share evidence between related forms such as “bill” and “billing”. A linear classifier makes a small baseline cheap to retrain. The confidence values still need calibration on representative traffic.

**Where did the safety layer help?** The model labeled “Somebody changed my password without permission” as access with 77.92% confidence. The explicit security phrase overrode the label. A request remained pending and no answer was generated.

**Why use a graph?** Branches make it possible to test that an unsafe request never reaches the provider. The classifier, eligibility decision, drafting, verification and hold steps can each fail independently. A deterministic article-only path offers a useful cost and latency baseline.

**What needs work before real use?** The articles describe a fictional product. The English FAQ list is intentionally narrow. Regex redaction misses some private data, reviewer text is trusted, and the audit history is ordinary application data. Add authenticated roles, isolation by customer, retention controls, reviewed documentation, calibrated probabilities and evaluation on authorized multilingual examples. Compare offline answers with provider drafts for quality, cost and time before widening automation.
