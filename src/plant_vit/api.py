"""HTTP API: uvicorn plant_vit.api:app"""

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from plant_vit.predict import Predictor

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    """Load the model once at start-up."""
    app.state.predictor = Predictor(os.getenv("CHECKPOINT_PATH", "outputs/best.pt"))
    yield


app = FastAPI(title="Plant Disease ViT", lifespan=lifespan)


@app.get("/health")
def health():
    """Report that the service is running and the model is loaded."""
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile):
    """Classify an uploaded leaf image."""
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="File is not a readable image") from error
    return {"predictions": app.state.predictor.predict(image)}
