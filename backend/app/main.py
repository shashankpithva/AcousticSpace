"""
AcousticSpace FastAPI Server - Week 3
AST + breathing + cadence alignment + suspicious segment detection

The AST's fine-tuned weights aren't in git. Without them, the Week 2
baseline CNN gives the verdict and the response says so.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .alignment import calculate_alignment
from .audio_pipeline import preprocess
from .breathing import analyze_breathing
from .cadence import analyze_cadence
from .config import ALLOWED_EXTENSIONS, AUDIO, PATHS
from .features import extract_all
from .schemas import (
    AnalyzeResponse,
    HealthResponse,
    KeyIndicators,
    ReverbFeatures,
)


USE_AST = PATHS.ast_weights.exists()
baseline = None

if USE_AST:
    from .ast_predict import predict_audio
    from .segments import find_suspicious_segments

    print("[startup] fine-tuned AST loaded.")
else:
    from ml.infer import get_predictor

    print("[startup] models/ast_model.pt is missing, using the baseline CNN.")

    baseline = get_predictor()

    if baseline is not None:
        print(f"[startup] baseline model loaded (val_acc={baseline.val_acc}).")
    else:
        print("[startup] no working baseline either, so no verdicts yet.")


app = FastAPI(
    title="AcousticSpace API",
    description="Deepfake audio detection",
    version=__version__,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "AcousticSpace API is running"
    }


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        service="acousticspace",
        version=__version__,
        sample_rate=AUDIO.sample_rate,
    )


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):

    ext = Path(file.filename or "").suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}",
        )

    tmp_path = None

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=ext,
    ) as tmp:

        shutil.copyfileobj(
            file.file,
            tmp,
        )

        tmp_path = Path(tmp.name)

    try:
        print("STEP 1: preprocess")

        y = preprocess(tmp_path)

        print("STEP 2: features")

        feats = extract_all(y)

        reverb = ReverbFeatures(
            **feats["reverb"]
        )

        mel = feats["mel_spectrogram"]

        print("STEP 3: prediction")

        if USE_AST:
            prediction = predict_audio(tmp_path)
            model_stage = "week3-ast"
            notes = (
                "This verdict comes from the fine-tuned transformer. "
                "The breathing and cadence checks don't affect it."
            )
        elif baseline is not None:
            prediction = baseline.predict(y)
            model_stage = "week2-baseline-cnn"
            notes = (
                "The transformer's fine-tuned weights "
                "(backend/models/ast_model.pt) are missing, so this "
                "verdict comes from the baseline CNN, and there is no "
                "score for each second. The breathing and cadence "
                "checks don't affect it."
            )
        else:
            prediction = {"prediction": "undetermined", "confidence": 0.0}
            model_stage = "week1-feature-extraction-only"
            notes = (
                "No verdict, because there is no trained model yet. "
                "Train the baseline (see backend/ml/README.md), "
                "then restart the API."
            )

        print("STEP 4: breathing analysis")

        breathing = analyze_breathing(
            tmp_path
        )

        print("STEP 5: cadence analysis")

        cadence = analyze_cadence(
            tmp_path
        )

        print("STEP 6: breathing/cadence alignment")

        alignment = calculate_alignment(
            breathing,
            cadence,
        )

        print("STEP 7: suspicious segments")

        segments = (
            find_suspicious_segments(tmp_path) if USE_AST else []
        )

        print("DONE")

        return AnalyzeResponse(
            filename=file.filename or "unknown",

            duration_s=float(
                feats["duration_s"]
            ),

            prediction=prediction["prediction"],

            confidence=prediction["confidence"],

            model_stage=model_stage,

            reverb=reverb,

            key_indicators=KeyIndicators(
                breathing_pattern=breathing["pattern"],

                vocal_cadence=cadence["pattern"],

                breathing_cadence_alignment=alignment["alignment"],

                breathing_cadence_score=alignment["alignment_score"],
            ),

            mel_shape=list(
                mel.shape
            ),

            suspicious_segments=segments,

            notes=notes,
        )

    except Exception as exc:
        print("ERROR:", exc)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    finally:
        if tmp_path is not None:
            tmp_path.unlink(
                missing_ok=True
            )