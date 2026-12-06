"""
agent.py
--------
The LangGraph "brain". It's a flowchart where each box is a Python function (a NODE)
and the arrows (EDGES) decide which box runs next:

    START
      |
  fetch_order ----(order not found / already handled)----> END
      |
  business_rules        <- deterministic checks (pincode, returns, COD...)
      |
  gemini_assessment     <- LLM second opinion + combined final score
      |
   [router]  ---- high risk ----> escalate_to_human ----> END
      |
      +--------- low risk  ----> auto_process       ----> END

Run `python agent.py` to triage all 5 test orders from the command line.
"""

import os
from typing import Literal, TypedDict

from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from database import (
    flag_for_human,
    get_order_details,
    init_db,
    update_order_status,
)

# ------------------------------- Settings ---------------------------------- #
# Model name is configurable because Google retires/renames models over time.
# Check https://ai.google.dev/gemini-api/docs/models for a current free-tier "flash" model.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

RISK_THRESHOLD = 50          # final score at or above this -> human review
RULE_WEIGHT = 0.6            # how much we trust hard business rules...
LLM_WEIGHT = 0.4             # ...versus the LLM's judgement


# ------------------------------ Graph state -------------------------------- #
class TriageState(TypedDict, total=False):
    """
    The 'shared notebook' passed between nodes. Each node reads what it needs and
    returns ONLY the keys it wants to add/change; LangGraph merges them in.
    """
    order_id: str
    order: dict | None
    rule_score: int
    rule_flags: list[str]
    hard_stop: bool            # True = a rule says "never auto-approve this"
    llm_score: int | None
    llm_reasoning: str
    final_score: int
    decision: str              # auto_approved | escalated | not_found | already_processed
    message: str


# --------------------- Structured output for Gemini ------------------------ #
class LLMAssessment(BaseModel):
    """The exact JSON shape we force Gemini to answer in."""
    risk_score: int            # 0 (safe) to 100 (very risky)
    reasoning: str             # 1-3 sentences a human can read
    suggested_action: Literal["approve", "escalate"]


_client: genai.Client | None = None   # kept alive for the whole program


def _get_client() -> genai.Client:
    """
    Create the Gemini client once, lazily, and keep a reference to it.
    (If we don't keep a reference, Python cleans the client up right after
    creating it, which closes its network connection mid-request.)
    """
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=api_key)
    return _client


# --------------------------------- Nodes ----------------------------------- #
def fetch_order(state: TriageState) -> dict:
    """Node 1: load the order from SQLite."""
    order = get_order_details(state["order_id"])

    if order is None:
        return {"order": None, "decision": "not_found",
                "message": f"Order {state['order_id']} does not exist."}

    # Idempotency: don't re-process an order that was already handled.
    if order["status"] != "PENDING":
        return {"order": order, "decision": "already_processed",
                "message": f"Order is already {order['status']}; nothing to do."}

    return {"order": order}


def business_rules(state: TriageState) -> dict:
    """Node 2: plain-Python risk rules. Fast, free, explainable, never hallucinate."""
    o = state["order"]
    score, flags, hard_stop = 0, [], False

    # Rule 1: a shipment with no valid 6-digit Indian pincode cannot be delivered.
    pincode = (o.get("pincode") or "").strip()
    if not pincode:
        score += 60; hard_stop = True
        flags.append("MISSING_PINCODE: no pincode on the delivery address")
    elif not (pincode.isdigit() and len(pincode) == 6):
        score += 60; hard_stop = True
        flags.append(f"INVALID_PINCODE: '{pincode}' is not a 6-digit pincode")

    # Rule 2: customer returns a lot (needs >=3 orders so one return isn't "100%").
    if o["total_orders"] >= 3 and o["return_rate"] >= 0.4:
        score += 40
        flags.append(f"HIGH_RETURN_RATE: {o['past_returns']} of {o['total_orders']} "
                     f"past orders returned ({int(o['return_rate'] * 100)}%)")

    # Rule 3: big Cash-on-Delivery orders are risky (refusal at the door).
    if o["payment_method"] == "COD" and o["order_value"] >= 15000:
        score += 20
        flags.append(f"HIGH_VALUE_COD: Rs.{o['order_value']:.0f} on Cash on Delivery")

    # Rule 4: brand-new customer + big order.
    if o["total_orders"] == 0 and o["order_value"] >= 15000:
        score += 15
        flags.append("NEW_CUSTOMER_HIGH_VALUE: first order and over Rs.15,000")

    return {"rule_score": min(score, 100), "rule_flags": flags, "hard_stop": hard_stop}


def gemini_assessment(state: TriageState) -> dict:
    """
    Node 3: ask Gemini for a second opinion, then blend it with the rule score.
    If Gemini fails (no key, rate limit, network), we fall back to rules only,
    so the system degrades gracefully instead of crashing.
    """
    o = state["order"]
    rule_score = state["rule_score"]

    prompt = f"""You are an e-commerce order risk analyst. Assess this order.

ORDER
- Order ID: {o['order_id']}
- Customer: {o['customer_name']} ({o['total_orders']} past orders, {o['past_returns']} returned, return rate {o['return_rate']})
- Value: Rs.{o['order_value']:.0f}, payment: {o['payment_method']}
- Delivery: {o['address_line']}, {o['city']}, pincode: {o['pincode'] or 'MISSING'}

BUSINESS RULES ALREADY TRIGGERED (score {rule_score}/100)
{chr(10).join('- ' + f for f in state['rule_flags']) or '- none'}

Give a risk_score from 0 (safe) to 100 (very risky), a short reasoning for a
human operations manager, and suggested_action ("approve" or "escalate")."""

    try:
        response = _get_client().models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction="You assess order risk. Be concise and factual. "
                                   "Only use the data provided; do not invent facts.",
                response_mime_type="application/json",   # force JSON output
                response_schema=LLMAssessment,           # ...in this exact shape
                temperature=0.0,                         # least random = more repeatable
            ),
        )
        assessment: LLMAssessment | None = response.parsed
        if assessment is None:
            raise ValueError("Gemini returned no parsable JSON")

        llm_score = max(0, min(100, int(assessment.risk_score)))
        final_score = round(RULE_WEIGHT * rule_score + LLM_WEIGHT * llm_score)
        reasoning = assessment.reasoning

    except Exception as exc:  # deliberately broad: ANY failure -> rules-only fallback
        llm_score = None
        final_score = rule_score
        reasoning = f"Gemini unavailable ({type(exc).__name__}: {exc}). Used business rules only."

    return {"llm_score": llm_score, "llm_reasoning": reasoning, "final_score": final_score}


def escalate_to_human(state: TriageState) -> dict:
    """Node 4a: human-in-the-loop. Park the order in the review queue."""
    reason = "; ".join(state["rule_flags"]) or "Elevated risk score"
    reason += f" | AI note: {state['llm_reasoning']}"
    flag_id = flag_for_human(state["order_id"], reason, state["final_score"])
    return {
        "decision": "escalated",
        "message": f"Flagged for human review (flag #{flag_id}, risk {state['final_score']}/100).",
    }


def auto_process(state: TriageState) -> dict:
    """Node 4b: low risk, so approve automatically."""
    update_order_status(state["order_id"], "AUTO_APPROVED",
                        f"Auto-approved, risk {state['final_score']}/100")
    return {
        "decision": "auto_approved",
        "message": f"Auto-approved (risk {state['final_score']}/100).",
    }


# ----------------------------- Conditional edges --------------------------- #
def route_after_fetch(state: TriageState) -> Literal["continue", "stop"]:
    """If fetch_order already set a decision (not found / already done), stop early."""
    return "stop" if state.get("decision") else "continue"


def route_by_risk(state: TriageState) -> Literal["escalate", "auto"]:
    """
    THE key business decision. Escalate when:
      - a hard-stop rule fired (the LLM can never override these), OR
      - the blended score reaches the threshold.
    """
    if state["hard_stop"] or state["final_score"] >= RISK_THRESHOLD:
        return "escalate"
    return "auto"


# ------------------------------- Build graph -------------------------------- #
def build_graph():
    graph = StateGraph(TriageState)

    graph.add_node("fetch_order", fetch_order)
    graph.add_node("business_rules", business_rules)
    graph.add_node("gemini_assessment", gemini_assessment)
    graph.add_node("escalate_to_human", escalate_to_human)
    graph.add_node("auto_process", auto_process)

    graph.add_edge(START, "fetch_order")
    graph.add_conditional_edges(
        "fetch_order", route_after_fetch,
        {"continue": "business_rules", "stop": END},
    )
    graph.add_edge("business_rules", "gemini_assessment")
    graph.add_conditional_edges(
        "gemini_assessment", route_by_risk,
        {"escalate": "escalate_to_human", "auto": "auto_process"},
    )
    graph.add_edge("escalate_to_human", END)
    graph.add_edge("auto_process", END)

    return graph.compile()


triage_graph = build_graph()   # built once, reused for every request


def run_triage(order_id: str) -> dict:
    """Run the whole graph for one order and return the final state."""
    return triage_graph.invoke({"order_id": order_id})


if __name__ == "__main__":
    init_db(reset=True)   # fresh data so every order is PENDING again
    print(triage_graph.get_graph().draw_mermaid())   # paste into https://mermaid.live
    for oid in ("ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004", "ORD-1005"):
        r = run_triage(oid)
        print(f"\n{oid} -> {r['decision'].upper()}")
        print(f"  rules={r.get('rule_score')} llm={r.get('llm_score')} final={r.get('final_score')}")
        for f in r.get("rule_flags", []):
            print(f"  - {f}")
        print(f"  AI: {r.get('llm_reasoning')}")
        print(f"  {r['message']}")
