import os
from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .classifier import train
from .llm import Chat
from .store import Conflict, Store, now
from .workflow import PRIVATE, build_graph, resolve


class Ticket(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", strict=True)
    message: str = Field(min_length=3, max_length=1200)


class Review(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", strict=True)
    response: str = Field(min_length=10, max_length=600)

    @field_validator("response")
    @classmethod
    def no_private_values(cls, value):
        if PRIVATE.search(value):
            raise ValueError("Remove private details")
        return value


def create_app(database=None, chat=None):
    db = Store(database or os.getenv("DATABASE_URL", "sqlite:///support.db"))
    graph = build_graph(chat)

    @asynccontextmanager
    async def lifespan(app):
        db.init()
        train()
        yield

    api = FastAPI(title="Support desk", version="1.0.0", lifespan=lifespan)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {"detail": "Invalid input. Check length, fields and private details."}, 422
        )

    @api.get("/health")
    def health():
        return {"status": "ready", "generation": "llm" if chat else "knowledge_base"}

    @api.post("/tickets", status_code=201)
    def submit(ticket: Ticket):
        state = resolve(ticket.message, graph)
        created = now()
        item = dict(
            state,
            id=uuid4().hex,
            created=created,
            history=[{"status": state["status"], "at": created, "reason": state["reason"]}],
        )
        return db.add(item, state["queue"])

    @api.get("/tickets")
    def tickets(
        status: Literal["pending", "auto_resolved", "human_resolved"] | None = None,
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        return db.list(status, limit, offset)

    @api.get("/tickets/{ticket_id}")
    def detail(ticket_id: str):
        row = db.get(ticket_id)
        if not row:
            raise HTTPException(404, "Unknown ticket")
        return row

    @api.post("/tickets/{ticket_id}/resolve")
    def close(ticket_id: str, review: Review):
        item = detail(ticket_id)
        event = {"status": "human_resolved", "at": now(), "reason": "reviewer_response"}
        try:
            return db.transition(
                ticket_id,
                "pending",
                {
                    "status": "human_resolved",
                    "reply": review.response,
                    "history": [*item["history"], event],
                },
            )
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.get("/analytics")
    def analytics():
        counts = db.summarize()
        totals = {
            s: sum(r["count"] for r in counts if r["status"] == s)
            for s in ("pending", "auto_resolved", "human_resolved")
        }
        n = sum(totals.values())
        return {
            **totals,
            "total": n,
            "resolution_rate": round((n - totals["pending"]) / n, 4) if n else 0,
            "queues": counts,
        }

    return api


app = create_app(chat=Chat.from_env())
