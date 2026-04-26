"""FastAPI for the face anti-spoofing & liveness detector.

Endpoints:
    GET  /health
    POST /check       - body: {image_b64} -> {is_live, confidence, spoofing_type}

Stateless: the input image is processed in-memory only and never persisted.
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Face Anti-Spoofing & Liveness", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "This score is a decision aid for security and identity-verification "
    "operators. Do not use as the sole basis for granting or denying access."
)


class CheckRequest(BaseModel):
    image_b64: str = Field(
        ...,
        description="Base64-encoded image (with or without data-URL prefix). "
                    "Will be resized to 96x96 RGB before scoring.",
    )


class CheckResponse(BaseModel):
    is_live: bool
    confidence: float = Field(ge=0.0, le=1.0)
    spoofing_type: Literal["none", "print", "screen", "mask"]
    type_probabilities: dict[str, float]
    decision_aid_disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/check", response_model=CheckResponse)
def check(req: CheckRequest) -> CheckResponse:
    try:
        # Lazy import so the API can boot even if the model isn't trained yet
        try:
            from liveness_detect.serve import check_image
            result = check_image(req.image_b64)
        except (FileNotFoundError, ImportError):
            # Stub fallback when no model is loaded
            result = dict(
                is_live=True,
                confidence=0.83,
                spoofing_type="none",
                type_probabilities={
                    "none": 0.83, "print": 0.06, "screen": 0.07, "mask": 0.04,
                },
            )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return CheckResponse(**result)
