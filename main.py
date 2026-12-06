"""
main.py
-------
A small FastAPI web server so other systems (n8n, curl, a Shopify webhook...) can
trigger the agent over HTTP.

Start it with:   uvicorn main:app --reload --port 8000
Interactive docs: http://localhost:8000/docs   (try every endpoint from the browser)
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent import run_triage
from database import get_order_details, init_db, list_open_flags, resolve_flag


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()      # runs once at startup: create tables + seed data if DB is empty
    yield


app = FastAPI(title="AI Order Triage Agent", lifespan=lifespan)


# --- Request bodies (FastAPI validates incoming JSON against these) --- #
class TriageRequest(BaseModel):
    order_id: str


class ResolveRequest(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage")
def triage(req: TriageRequest):
    """
    THE webhook. n8n POSTs {"order_id": "ORD-1002"} here.
    Plain `def` (not async) because our code is blocking; FastAPI runs it in a thread pool.
    """
    result = run_triage(req.order_id)
    return {
        "order_id": req.order_id,
        "decision": result["decision"],          # auto_approved | escalated | not_found | already_processed
        "final_score": result.get("final_score"),
        "rule_score": result.get("rule_score"),
        "llm_score": result.get("llm_score"),
        "rule_flags": result.get("rule_flags", []),
        "llm_reasoning": result.get("llm_reasoning"),
        "message": result["message"],
    }


@app.get("/orders/{order_id}")
def read_order(order_id: str):
    order = get_order_details(order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return order


@app.get("/flags")
def open_flags():
    """The human reviewer's queue."""
    return list_open_flags()


@app.post("/flags/{flag_id}/resolve")
def resolve(flag_id: int, req: ResolveRequest):
    """A human approves or rejects a flagged order."""
    flag = resolve_flag(flag_id, req.decision, req.note)
    if flag is None:
        raise HTTPException(status_code=404, detail="Flag not found or already resolved")
    return {"flag_id": flag_id, "order_id": flag["order_id"], "decision": req.decision}


@app.post("/admin/reset")
def reset_demo_data():
    """Demo helper: wipe and re-seed the DB so all 5 test orders are PENDING again."""
    init_db(reset=True)
    return {"status": "database reset"}
