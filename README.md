# AI Order Triage & Exception Resolution Agent

An agent that reviews incoming e-commerce orders, catches risky ones (bad address, high return history, large cash-on-delivery), and sends them to a human reviewer. Safe orders are approved automatically.

Runs entirely on a free local stack: **LangGraph, Google Gemini API, SQLite, FastAPI and n8n**.

![Agent flowchart](flowchart.png)

## The problem

Operations teams lose time on orders that cannot ship or are likely to be returned: missing pincodes, serial returners, large COD orders from new customers. Reviewing every order by hand does not scale, and letting an LLM approve or reject orders on its own is too risky.

## How it works

1. **n8n** receives a new order through a webhook and calls the agent over HTTP.
2. **LangGraph** runs the order through a graph of steps:
   - `fetch_order` loads the order and customer history from SQLite
   - `business_rules` applies deterministic risk rules (pincode validity, return rate, COD value, new customer)
   - `gemini_assessment` asks Gemini for a structured risk score and short reasoning, then blends it with the rule score (60% rules, 40% LLM)
   - a **conditional edge** routes the order: high risk goes to `escalate_to_human`, low risk goes to `auto_process`
3. Escalated orders land in a **review queue** (`GET /flags`). A human approves or rejects them (`POST /flags/{id}/resolve`).
4. n8n branches on the returned `decision` (for example to notify a person on Slack or email).

## Design decisions

- **The LLM advises, code decides.** Gemini never writes to the database. Plain Python functions do all reads and writes.
- **Hard stops cannot be overridden.** A missing or invalid pincode always escalates, whatever the LLM says.
- **Graceful degradation.** If Gemini is unavailable (bad key, rate limit, network), the agent falls back to rules only instead of failing.
- **Structured output.** Gemini is forced to answer in a fixed JSON schema (score, reasoning, suggested action).
- **Idempotent.** An order that is not `PENDING` is not processed twice.

## Tech stack

| Tool | Why |
|---|---|
| LangGraph | Explicit, debuggable control flow with shared state and conditional routing |
| Gemini API (`google-genai`) | Free tier, structured JSON output |
| SQLite | Real SQL with joins and transactions, no server to install |
| FastAPI | Small HTTP layer with automatic interactive docs at `/docs` |
| n8n | Free, self-hosted workflow automation that can reach `localhost` |

## Test data

| Order | Scenario | Result |
|---|---|---|
| ORD-1001 | Loyal customer, prepaid, valid pincode | Auto-approved |
| ORD-1002 | Missing pincode | Escalated |
| ORD-1003 | 60% return rate, Rs.18,999 COD | Escalated |
| ORD-1004 | Small COD order, healthy customer | Auto-approved |
| ORD-1005 | Invalid pincode, new customer, Rs.24,500 COD | Escalated (score 95) |

## Run it locally

Requires Python 3.10+ and Node.js 20+. Get a free Gemini key at https://aistudio.google.com/apikey.

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

set GEMINI_API_KEY=your-key      # macOS/Linux: export GEMINI_API_KEY=your-key
set GEMINI_MODEL=gemini-3.5-flash-lite   # optional, defaults to this

python agent.py                  # runs all 5 test orders in the terminal
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000/docs to try the API.

### With n8n

```bash
npx n8n
```

Open http://localhost:5678 and import `n8n-workflow.json` (workflow menu, then Import from file). Publish the workflow, then send an order:

```bash
curl -X POST http://localhost:5678/webhook/new-order \
  -H "Content-Type: application/json" \
  -d '{"order_id": "ORD-1003"}'
```

Use `/webhook-test/new-order` while testing in the editor (click Execute workflow first).

## API

| Endpoint | Purpose |
|---|---|
| `POST /triage` | Run the agent on `{"order_id": "..."}` |
| `GET /flags` | Open human review queue |
| `POST /flags/{id}/resolve` | Human approves or rejects |
| `GET /orders/{id}` | Order details and status |
| `POST /admin/reset` | Reset demo data |

## Screenshots

**n8n workflow**

![n8n workflow](screenshots/1-n8n-canvas.png)

**Successful run**

![n8n execution](screenshots/2-n8n-executions.png)

**Agent decision with rules and Gemini reasoning**

![Triage response](screenshots/3-triage-response.png)

**Human review queue**

![Review queue](screenshots/4-flags-queue.png)

## Limitations and next steps

- `/triage` has no authentication. A real deployment needs an API key or shared secret between n8n and the agent.
- SQLite suits a demo. Production would use Postgres.
- Gemini's free tier is rate limited, so orders are processed one at a time.
- Add an audit table that logs every decision, and automated tests for the business rules.
- Replace the placeholder n8n nodes with real Slack or email notifications.
