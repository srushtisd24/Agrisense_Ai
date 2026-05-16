"""
Detection Router — CNN-based Plant Disease Detection
POST /detect  →  Accepts leaf image, returns disease prediction

► Place your trained model at:  backend/models/crop_disease_model.h5
"""

from fastapi import APIRouter, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List
import logging
import io
import os
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)
router = APIRouter()

# ─────────────────────────────────────────────────────────────
# MODEL CONFIG
# ─────────────────────────────────────────────────────────────

CNN_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "crop_disease_model.h5"
)

IMG_SIZE = (224, 224)

# ── CLASS NAMES — exact folder names from balanced_dataset, ALPHABETICAL ──
# This order MUST match the order your model was trained on.
# Folder names (27 classes):
CLASS_NAMES = [
    # Exact folder names from balanced_dataset (27 classes, Python sorted order)
    # NOTE: Tomato folders use THREE underscores (Tomato___)
    "Cotton_Alternaria_Leaf_Spot",   # 0
    "Cotton_Bacterial_Blight",   # 1
    "Cotton_Fusarium_Wilt",   # 2
    "Cotton_Healthy_Leaf",   # 3
    "Cotton_Verticillium_Wilt",   # 4
    "Maize_Blight",   # 5
    "Maize_Common_Rust",   # 6
    "Maize_Gray_Leaf_Spot",   # 7
    "Maize_Healthy",   # 8
    "Rice_Bacterial_leaf_blight",   # 9
    "Rice_Brown_spot",  # 10
    "Rice_Leaf_smut",  # 11
    "Sugarcane_Healthy",  # 12
    "Sugarcane_Mosaic",  # 13
    "Sugarcane_RedRot",  # 14
    "Sugarcane_Rust",  # 15
    "Sugarcane_Yellow",  # 16
    "Tomato___Bacterial_spot",  # 17
    "Tomato___Early_blight",  # 18
    "Tomato___Late_blight",  # 19
    "Tomato___Leaf_Mold",  # 20
    "Tomato___Septoria_leaf_spot",  # 21
    "Tomato___Spider_mites Two-spotted_spider_mite",  # 22
    "Tomato___Target_Spot",  # 23
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",  # 24
    "Tomato___Tomato_mosaic_virus",  # 25
    "Tomato___healthy",  # 26
    # class 27 = "cnn" junk folder (if present) — masked in inference
    "cnn",                                              # 27
]

# Real class count (exclude the accidental 'cnn' folder)
VALID_CLASS_COUNT = 27

# ── Crop & disease extracted from class name ──
def parse_class(class_name: str):
    """Extract crop and disease from class name.
    Handles both formats:
      Tomato___Disease  (3 underscores — your actual folder format)
      Cotton_Disease    (single underscore)
    """
    crop_prefixes = ["Cotton", "Maize", "Rice", "Sugarcane", "Tomato"]
    for prefix in crop_prefixes:
        # Try 3-underscore separator first (Tomato___), then 2 (Tomato__), then 1
        for sep in ["___", "__", "_"]:
            if class_name.startswith(prefix + sep):
                disease = class_name[len(prefix)+len(sep):]
                disease = disease.replace("_", " ").strip()
                return prefix, disease
    return class_name, "Unknown"


# ─────────────────────────────────────────────────────────────
# Response Schemas
# ─────────────────────────────────────────────────────────────
class Prediction(BaseModel):
    label: str
    confidence: float

class DetectionResult(BaseModel):
    disease: str
    crop: str
    severity: str
    confidence: float
    top_predictions: List[Prediction]
    model_version: str = "cnn-v1"


# ─────────────────────────────────────────────────────────────
# CNN MODEL LOADER
# ─────────────────────────────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is not None:
        return _model

    model_path = os.path.abspath(CNN_MODEL_PATH)
    if not os.path.exists(model_path):
        raise RuntimeError(
            f"Model file not found: {model_path}\n"
            f"Place your crop_disease_model.h5 in backend/models/"
        )

    try:
        import tensorflow as tf
        _model = tf.keras.models.load_model(model_path)
        logger.info(f"✅ CNN model loaded: {model_path}  |  Output classes: {_model.output_shape[-1]}")
        # Check if model has built-in preprocessing
        first_layer = _model.layers[1].__class__.__name__
        logger.info(f"   First layer after input: {first_layer}")
        if "Rescaling" in first_layer or "Normalization" in first_layer:
            logger.info("   ✅ Model has built-in preprocessing — sending raw uint8 pixels (no /255)")
        else:
            logger.warning("   ⚠️  Model has NO built-in preprocessing — check preprocess_image()")
        # Sanity check
        if _model.output_shape[-1] != len(CLASS_NAMES):
            logger.warning(
                f"⚠️  Model output shape ({_model.output_shape[-1]}) != "
                f"CLASS_NAMES length ({len(CLASS_NAMES)}). "
                f"Check that CLASS_NAMES are in the exact alphabetical order "
                f"your ImageDataGenerator/flow_from_directory used."
            )
        return _model
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


# ─────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    NOTE: Do NOT divide by 255 here.
    This model has a built-in Rescaling(1/255) layer as its first layer.
    Dividing by 255 here AND in the model = dividing by 255 twice = wrong predictions.
    Send raw uint8 values (0-255) as float32.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype="float32")   # ← NO /255 — model handles it internally
    return np.expand_dims(arr, axis=0)     # shape: (1, 224, 224, 3)


# ─────────────────────────────────────────────────────────────
# SEVERITY
# ─────────────────────────────────────────────────────────────
def compute_severity(disease: str, confidence: float) -> str:
    if "healthy" in disease.lower():
        return "Healthy"
    if confidence < 0.60:
        return "Mild"
    if confidence < 0.85:
        return "Moderate"
    return "Severe"


# ─────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────
def run_inference(image_bytes: bytes) -> DetectionResult:
    model = get_model()
    arr   = preprocess_image(image_bytes)
    preds = model.predict(arr, verbose=0)[0]   # shape: (27,)

    # Mask out the garbage 'cnn' class (index 27) before picking top predictions
    preds_masked = preds.copy()
    if len(preds_masked) > VALID_CLASS_COUNT:
        preds_masked[VALID_CLASS_COUNT:] = 0.0  # zero out cnn and any other garbage classes

    top_indices = preds_masked.argsort()[-3:][::-1]

    top_predictions = [
        Prediction(label=CLASS_NAMES[i], confidence=float(preds[i]))
        for i in top_indices
        if CLASS_NAMES[i] != "cnn"
    ]

    best_class = CLASS_NAMES[top_indices[0]]
    best_conf  = float(preds[top_indices[0]])
    crop, disease = parse_class(best_class)

    return DetectionResult(
        disease=disease,
        crop=crop,
        severity=compute_severity(disease, best_conf),
        confidence=best_conf,
        top_predictions=top_predictions,
    )


# ─────────────────────────────────────────────────────────────
# API ENDPOINT
# ─────────────────────────────────────────────────────────────
@router.post(
    "/detect",
    response_model=DetectionResult,
    summary="Detect plant disease from leaf image"
)
async def detect_disease(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (jpeg, png, webp)")

    image_bytes = await file.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 10MB)")

    try:
        result = run_inference(image_bytes)
        logger.info(f"Detection: {result.crop} — {result.disease} ({result.confidence:.2%})")
        return result

    except RuntimeError as e:
        logger.error(f"Model error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Detection error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")
