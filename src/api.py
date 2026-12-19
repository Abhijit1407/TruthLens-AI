"""FastAPI service for TruthLens AI headline classification."""
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, field_validator

MIN_CHARS = 5
MAX_CHARS = 500

log = logging.getLogger("truthlens")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = None
    try:
        # Imported here so the API module loads (and can be tested) without torch.
        from src.text_classifier import TextClassifier

        app.state.classifier = TextClassifier()
        log.info("Model loaded")
    except FileNotFoundError as exc:
        log.error("%s", exc)
    yield


app = FastAPI(title="TruthLens AI", version="0.1.0", lifespan=lifespan)


def get_classifier():
    """Return the loaded classifier, or None. Tests override this."""
    return app.state.classifier


class PredictRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def check_length(cls, value: str) -> str:
        value = value.strip()
        if not MIN_CHARS <= len(value) <= MAX_CHARS:
            raise ValueError(f"text must be {MIN_CHARS} to {MAX_CHARS} characters")
        return value


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


@app.get("/health")
def health(classifier=Depends(get_classifier)):
    loaded = classifier is not None
    return {"status": "ok" if loaded else "model_not_loaded", "model_loaded": loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, classifier=Depends(get_classifier)):
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Model weights are not loaded. Set MODEL_PATH and restart.",
        )
    return classifier.predict(request.text)