"""Three-route inference service for the locked LiftLens propensity scorer.

Explicit validated pre-contact schema; forbids both 'duration' and all unknown
keys. No accounts, persistence, campaign actions, or payload logging.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from liftlens.data import APPROVED_FEATURES
from liftlens.scorer import PropensityScorer

Job = Literal[
    "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
    "retired", "self-employed", "services", "student", "technician",
    "unemployed", "unknown",
]


class Prospect(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    age: int = Field(ge=18, le=120)
    job: Job
    marital: Literal["divorced", "married", "single"]
    education: Literal["primary", "secondary", "tertiary", "unknown"]
    default: Literal["no", "yes"]
    balance: int = Field(ge=-1_000_000, le=10_000_000)
    housing: Literal["no", "yes"]
    loan: Literal["no", "yes"]
    pdays: int = Field(ge=-1, le=10_000)
    previous: int = Field(ge=0, le=10_000)
    poutcome: Literal["failure", "other", "success", "unknown"]


if set(Prospect.model_fields) != set(APPROVED_FEATURES):
    raise RuntimeError("API schema does not match fitted model input feature contract")


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prospects: list[Prospect] = Field(min_length=1, max_length=25)


class Prediction(BaseModel):
    probability: float = Field(ge=0, le=1)
    model_id: str
    model_family: str
    calibration: str


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    count: int


def create_app(scorer: PropensityScorer | None = None) -> FastAPI:
    """Optional injected scorer is for unit tests; production always loads trusted disk artifact."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.scorer = scorer if scorer is not None else PropensityScorer.load()
        yield
        app.state.scorer = None

    api = FastAPI(
        title="LiftLens — Retrospective Term-Deposit Propensity API",
        version="0.1.0",
        description="Predicts historical subscription propensity, NOT causal uplift or real-campaign impact.",
        lifespan=lifespan,
    )

    def predict_item(model: PropensityScorer, item: Prospect, probability: float) -> Prediction:
        return Prediction(
            probability=probability,
            model_id=model.model_id,
            model_family=model.model_family,
            calibration=model.calibration,
        )

    @api.get("/health")
    def health(request: Request):
        model: PropensityScorer = request.app.state.scorer
        return {"status": "ok", "model_loaded": True, "model_id": model.model_id}

    @api.post("/predict", response_model=Prediction)
    def predict(prospect: Prospect, request: Request):
        model: PropensityScorer = request.app.state.scorer
        score = model.predict([prospect.model_dump()])[0]
        return predict_item(model, prospect, score)

    @api.post("/batch", response_model=BatchResponse)
    def predict_batch(payload: BatchRequest, request: Request):
        model: PropensityScorer = request.app.state.scorer
        scores = model.predict([p.model_dump() for p in payload.prospects])
        return BatchResponse(
            predictions=[predict_item(model, prospect, score)
                         for prospect, score in zip(payload.prospects, scores)],
            count=len(scores),
        )

    return api


app = create_app()
