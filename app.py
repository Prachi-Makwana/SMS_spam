from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predict import predict_sms


MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "sms_spam_pipeline.joblib"

app = FastAPI(title="SMS Spam Detection API", version="1.0.0")


class PredictionRequest(BaseModel):
    sms: str = Field(strict=True, min_length=1)


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, object]:
    if not request.sms.strip():
        raise HTTPException(status_code=422, detail="SMS input cannot be empty.")

    try:
        prediction, probabilities = predict_sms(request.sms, MODEL_PATH)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "prediction": prediction,
        "probabilities": probabilities,
    }
