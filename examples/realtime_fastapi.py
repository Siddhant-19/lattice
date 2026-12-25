"""Real-time tagging behind an HTTP endpoint (an example, not part of the library).

    pip install "lattice-tags[laya,serve]"
    LATTICE_SPEC=examples/feedback/feedback-v1.yaml LATTICE_CALIBRATION=calibration.json \\
        uvicorn examples.realtime_fastapi:app --port 8000

    curl -s localhost:8000/tag -H 'content-type: application/json' \\
        -d '{"text": "Checkout keeps failing on UPI for everyone", "context": {"merchant_tier": "mid"}}'

Rules that matter for real time:
* Build ONE Tagger at start-up (loading takes seconds) and reuse it for every request.
* One process holds one copy of the model (~1-2 GB RAM). For more throughput run several worker
  processes (`uvicorn --workers N`) or send small batches to /tag-batch.
* The Tagger serialises model calls internally, so the endpoint can be a plain `def` (FastAPI runs it
  in a thread pool) without corrupting state.
Set LATTICE_BACKEND=fake to try it without downloading the model.
"""


import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lattice import Tagger

STATE: dict[str, Tagger] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    spec = os.environ.get("LATTICE_SPEC", "examples/feedback/feedback-v1.yaml")
    calibration = os.environ.get("LATTICE_CALIBRATION") or None
    backend = os.environ.get("LATTICE_BACKEND") or None
    STATE["tagger"] = Tagger.from_spec(spec, calibration=calibration, backend=backend)  # load once
    yield
    STATE.clear()


app = FastAPI(title="Lattice real-time tagging", lifespan=lifespan)


class TagRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)
    context: dict[str, Any] = Field(default_factory=dict)


class TagBatchRequest(BaseModel):
    items: list[TagRequest] = Field(min_length=1, max_length=64)


@app.get("/health")
def health() -> dict[str, Any]:
    t = STATE.get("tagger")
    return {"ok": t is not None, "spec": t.spec.spec if t else None,
            "calibrated": bool(t and t.calibration is not None)}


@app.post("/tag")
def tag(req: TagRequest) -> dict[str, Any]:
    t = STATE.get("tagger")
    if t is None:
        raise HTTPException(503, "model not loaded")
    return t.tag(req.text, context=req.context)


@app.post("/tag-batch")
def tag_batch(req: TagBatchRequest) -> list[dict[str, Any]]:
    t = STATE.get("tagger")
    if t is None:
        raise HTTPException(503, "model not loaded")
    return t.tag_many([i.text for i in req.items], [i.context for i in req.items])
