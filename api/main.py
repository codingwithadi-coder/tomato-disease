"""FastAPI service for tomato leaf disease detection."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:  # `uvicorn main:app` from api/ or `uvicorn api.main:app` from the root
    from inference import get_model
except ImportError:  # pragma: no cover
    from api.inference import get_model


class HealthResponse(BaseModel):
    status: str
    backend: str
    model: str | None
    classes: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = get_model()
    print(f"[api] ready - backend={model.backend}, classes={len(model.labels)}")
    yield


app = FastAPI(
    title="Tomato Leaf Disease Detection API",
    description="MobileNetV2-based classifier for 10 tomato leaf conditions (PlantVillage).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten for production
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root():
    return {"name": "tomato-disease-api", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse)
def health():
    model = get_model()
    return HealthResponse(
        status="ok",
        backend=model.backend,
        model=model.metadata.get("model"),
        classes=len(model.labels),
    )


@app.get("/classes")
def classes():
    model = get_model()
    return {
        "count": len(model.labels),
        "classes": [
            {
                "class": label,
                "label": model.display_names[i],
                "severity": model.class_info.get(label, {}).get("severity", "unknown"),
                "advice": model.class_info.get(label, {}).get("advice", ""),
            }
            for i, label in enumerate(model.labels)
        ],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = Query(3, ge=1, le=10)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image (JPEG/PNG/WEBP)")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        return get_model().predict(raw, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...), top_k: int = Query(3, ge=1, le=10)):
    if len(files) > 16:
        raise HTTPException(status_code=400, detail="Maximum 16 images per request")
    results = []
    for file in files:
        try:
            results.append({"filename": file.filename, **get_model().predict(await file.read(), top_k=top_k)})
        except ValueError as exc:
            results.append({"filename": file.filename, "error": str(exc)})
    return {"count": len(results), "results": results}
