"""
Recommend Router — Local RAG Model
POST /recommend  →  Returns structured treatment, prevention, organic advice

Model loading priority (all local — no external API):
  1. FAISS + SentenceTransformer
       backend/models/agrisense_RAG_model/faiss_index.bin  +  doc_store.pkl
  2. HuggingFace T5 (seq2seq)
       backend/models/agrisense_RAG_model/config.json  +  weights
  3. Custom pickle
       backend/models/agrisense_RAG_model/model.pkl  (or rag_model.pkl / agrisense_rag.pkl)
  4. Built-in keyword knowledge base  ← always available, no model files needed
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import logging, json, os, re

logger = logging.getLogger(__name__)
router = APIRouter()

# ─── Paths ───────────────────────────────────────────────────────────────────
RAG_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "agrisense_RAG_model")
T5_MODEL_DIR  = os.path.join(RAG_MODEL_DIR, "agrisense_RAG_model")

# ─── Schemas ─────────────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    disease: str
    crop: Optional[str] = None
    query: Optional[str] = None

class RecommendResult(BaseModel):
    disease: str
    crop: str
    treatment: List[str]
    prevention: List[str]
    organic: List[str]
    sources: List[str]
    rag_answer: Optional[str] = None
    model_version: str = "rag-v1"


# ─────────────────────────────────────────────────────────────────────────────
# BUILT-IN AGRICULTURE KNOWLEDGE BASE
# ─────────────────────────────────────────────────────────────────────────────
AGRI_KNOWLEDGE_BASE = [
    # ── Sugarcane ──
    {"id": "sc1", "crop": "sugarcane", "disease": "red rot", "keywords": ["sugarcane", "red rot", "colletotrichum"],
     "text": "Sugarcane Red Rot (Colletotrichum falcatum): Reddening of internal tissues with white patches. Most destructive sugarcane disease. Treatment: Use disease-free sets/setts; treat setts with carbendazim (0.1%) before planting; remove and burn infected clumps. Organic: hot water treatment of setts at 50°C for 2 hours; apply Trichoderma to soil."},
    {"id": "sc2", "crop": "sugarcane", "disease": "mosaic", "keywords": ["sugarcane", "mosaic", "virus"],
     "text": "Sugarcane Mosaic Virus: Yellow-green mosaic pattern on leaves, stunted growth. Spread by aphids. Treatment: No cure — remove and destroy infected plants; control aphid vectors with imidacloprid; use resistant varieties (CoC 671, Co 86032). Organic: neem oil spray to control aphid vectors."},
    {"id": "sc3", "crop": "sugarcane", "disease": "rust", "keywords": ["sugarcane", "rust", "puccinia"],
     "text": "Sugarcane Rust (Puccinia melanocephala): Brown-orange pustules on leaves. Treatment: Propiconazole or tebuconazole fungicide spray; plant resistant varieties. Organic: sulfur-based fungicide spray; remove heavily infected leaves."},
    {"id": "sc4", "crop": "sugarcane", "disease": "yellow leaf", "keywords": ["sugarcane", "yellow", "yellowing"],
     "text": "Sugarcane Yellow Leaf Disease (ScYLV): Yellowing of midrib on underside of leaf, leaf tip drying. Spread by aphids. Treatment: Use virus-free planting material; control aphids with thiamethoxam; rogue out infected plants. Organic: neem-based aphid control; hot water seed treatment."},
    {"id": "sc5", "crop": "sugarcane", "disease": "smut", "keywords": ["sugarcane", "smut", "ustilago"],
     "text": "Sugarcane Smut (Ustilago scitaminea): Black whip-like structure emerging from the shoot. Treatment: Hot water treatment of setts (50°C, 2h); use resistant varieties; remove and burn smutted shoots. Organic: biocontrol with Trichoderma; sett treatment with Pseudomonas fluorescens."},

    # ── Cotton ──
    {"id": "ct1", "crop": "cotton", "disease": "alternaria leaf spot", "keywords": ["cotton", "alternaria", "leaf spot", "blight"],
     "text": "Cotton Alternaria Leaf Spot (Alternaria macrospora): Dark brown circular spots with yellow halo on leaves. Treatment: Mancozeb 75 WP (2g/L) or carbendazim spray; remove infected leaves. Organic: neem oil (3ml/L) spray; copper oxychloride (3g/L)."},
    {"id": "ct2", "crop": "cotton", "disease": "bacterial blight", "keywords": ["cotton", "bacterial blight", "xanthomonas"],
     "text": "Cotton Bacterial Blight (Xanthomonas axonopodis): Angular water-soaked spots on leaves turning brown, black arm on stem. Treatment: Streptocycline (100ppm) + copper oxychloride spray; use certified disease-free seed; avoid overhead irrigation. Organic: copper-based bactericide (Bordeaux mixture 1%)."},
    {"id": "ct3", "crop": "cotton", "disease": "fusarium wilt", "keywords": ["cotton", "fusarium", "wilt"],
     "text": "Cotton Fusarium Wilt (Fusarium oxysporum): Yellowing and wilting from lower leaves upward, brown vascular discoloration. Treatment: Carbendazim seed treatment (2g/kg); soil drench with carbendazim; crop rotation for 3+ years. Organic: Trichoderma viride (4g/kg seed); neem cake soil application."},
    {"id": "ct4", "crop": "cotton", "disease": "verticillium wilt", "keywords": ["cotton", "verticillium", "wilt"],
     "text": "Cotton Verticillium Wilt (Verticillium dahliae): Interveinal chlorosis, browning of vascular tissue. Treatment: No effective chemical cure; use resistant varieties; long crop rotations (5+ years); soil solarization. Organic: Trichoderma-enriched compost; mustard seed meal soil incorporation."},

    # ── Maize ──
    {"id": "mz1", "crop": "maize", "disease": "blight", "keywords": ["maize", "blight", "turcicum", "corn blight"],
     "text": "Maize Blight (Exserohilum turcicum / Helminthosporium): Long grayish-green cigar-shaped lesions on leaves. Treatment: Mancozeb or propiconazole + tebuconazole spray; plant resistant hybrids (HQPM-7, DHM-117). Organic: Trichoderma-based biocontrol; remove crop debris after harvest."},
    {"id": "mz2", "crop": "maize", "disease": "common rust", "keywords": ["maize", "corn rust", "puccinia", "rust"],
     "text": "Maize Common Rust (Puccinia sorghi): Brick-red oval pustules on both leaf surfaces. Treatment: Propiconazole or tebuconazole fungicide at early pustule stage; plant resistant hybrids. Organic: Sulfur-based spray; scout fields in cool humid weather."},
    {"id": "mz3", "crop": "maize", "disease": "gray leaf spot", "keywords": ["maize", "gray leaf spot", "cercospora"],
     "text": "Maize Gray Leaf Spot (Cercospora zeae-maydis): Narrow rectangular grayish lesions parallel to leaf veins. Treatment: Triazole + strobilurin fungicides; reduce corn-on-corn planting; till crop residue. Organic: Crop rotation; resistant variety selection."},

    # ── Rice ──
    {"id": "ri1", "crop": "rice", "disease": "bacterial leaf blight", "keywords": ["rice", "bacterial blight", "xanthomonas"],
     "text": "Rice Bacterial Leaf Blight (Xanthomonas oryzae): Water-soaked to yellowish stripes on leaf margins, entire leaf drying. Treatment: Copper oxychloride (3g/L) or streptomycin sulfate spray; avoid excessive nitrogen; drain flooded fields during outbreak. Organic: Pseudomonas fluorescens (10g/L) spray; potassium silicate foliar spray."},
    {"id": "ri2", "crop": "rice", "disease": "brown spot", "keywords": ["rice", "brown spot", "helminthosporium"],
     "text": "Rice Brown Spot (Helminthosporium oryzae / Bipolaris): Oval brown spots with gray center on leaves and glumes. Treatment: Mancozeb or iprodione spray; balanced fertilization (especially potassium). Organic: Neem oil spray (3ml/L); seed treatment with Pseudomonas fluorescens."},
    {"id": "ri3", "crop": "rice", "disease": "leaf smut", "keywords": ["rice", "leaf smut", "entyloma"],
     "text": "Rice Leaf Smut (Entyloma oryzae): Small angular black spots on both leaf surfaces. Generally minor disease. Treatment: Mancozeb 75 WP spray if severe; improve drainage; balanced nutrition. Organic: Copper oxychloride spray; avoid dense planting."},

    # ── Tomato ──
    {"id": "tm1", "crop": "tomato", "disease": "late blight", "keywords": ["phytophthora", "late blight", "tomato blight"],
     "text": "Tomato Late Blight (Phytophthora infestans): Dark water-soaked lesions on leaves, white sporulation on undersides, rapid tissue death. Treatment: Copper fungicides, chlorothalonil, mancozeb. Apply preventively in humid conditions. Remove infected tissue immediately. Organic: Copper sulfate spray, Bacillus subtilis."},
    {"id": "tm2", "crop": "tomato", "disease": "early blight", "keywords": ["alternaria", "early blight", "target spot"],
     "text": "Tomato Early Blight (Alternaria solani): Circular dark spots with concentric rings. Affects lower leaves first. Treatment: Chlorothalonil, azoxystrobin, mancozeb every 7-10 days. Organic: Neem oil, copper-based sprays, crop rotation."},
    {"id": "tm3", "crop": "tomato", "disease": "bacterial spot", "keywords": ["bacterial spot", "xanthomonas"],
     "text": "Tomato Bacterial Spot (Xanthomonas vesicatoria): Small water-soaked spots turning dark brown with yellow halo. Treatment: Copper bactericides + mancozeb. Prevention: disease-free seed, avoid overhead irrigation."},
    {"id": "tm4", "crop": "tomato", "disease": "leaf mold", "keywords": ["leaf mold", "cladosporium"],
     "text": "Tomato Leaf Mold (Cladosporium fulvum): Yellow patches on upper leaf surface, olive-green mold below. Treatment: Chlorothalonil, mancozeb. Improve ventilation. Organic: Sulfur-based fungicides."},
    {"id": "tm5", "crop": "tomato", "disease": "septoria leaf spot", "keywords": ["septoria", "leaf spot"],
     "text": "Tomato Septoria Leaf Spot: Small circular spots with dark borders and light centers. Treatment: Chlorothalonil, copper fungicides, mancozeb. Remove infected leaves. Rotate crops annually."},
    {"id": "tm6", "crop": "tomato", "disease": "yellow leaf curl virus", "keywords": ["yellow leaf curl", "tylcv", "virus", "whitefly"],
     "text": "Tomato Yellow Leaf Curl Virus (TYLCV): Upward leaf curling, yellowing, stunted growth. Spread by whitefly. Treatment: No cure — control whitefly with imidacloprid or thiamethoxam; use reflective mulch; remove infected plants. Organic: Yellow sticky traps; neem oil spray for whitefly control."},
    {"id": "tm7", "crop": "tomato", "disease": "mosaic virus", "keywords": ["mosaic virus", "tobamovirus"],
     "text": "Tomato Mosaic Virus (ToMV): Mosaic pattern of light and dark green on leaves, leaf distortion. Treatment: No cure; disinfect tools with bleach; wash hands; remove infected plants. Use resistant varieties (tm-2 gene). Organic: Milk spray (10% solution) as preventive."},

    # ── General ──
    {"id": "gen1", "crop": "general", "disease": "general", "keywords": ["prevention", "crop rotation", "resistant varieties"],
     "text": "General Disease Prevention: 1) Crop rotation — never plant same family 2+ consecutive years. 2) Use certified disease-resistant varieties. 3) Drip irrigation instead of overhead to reduce leaf wetness. 4) Proper plant spacing for air circulation. 5) Remove and destroy infected plant material — never compost diseased material. 6) Scout fields weekly. 7) Neem oil (5ml/L) as broad-spectrum organic preventive spray every 14 days."},
],
     "text": "General Disease Prevention: 1) Crop rotation — never plant same family 2+ consecutive years. 2) Use certified disease-resistant/tolerant varieties. 3) Drip irrigation instead of overhead to reduce leaf wetness. 4) Proper plant spacing for air circulation. 5) Remove and destroy infected plant material — never compost diseased material. 6) Scout fields weekly. 7) Calibrate spray equipment for proper coverage."},
]


def retrieve_from_knowledge_base(disease: str, crop: str, query: Optional[str], top_k: int = 3) -> List[str]:
    """Keyword-scored retrieval over the built-in knowledge base."""
    search_terms = set()
    for text in [disease, crop, query or ""]:
        search_terms.update(text.lower().split())

    scored = []
    for doc in AGRI_KNOWLEDGE_BASE:
        score = 0
        doc_text = (doc["disease"] + " " + doc["crop"] + " " + " ".join(doc["keywords"]) + " " + doc["text"]).lower()
        for term in search_terms:
            if term in doc_text:
                score += 1
        if disease.lower() in doc["disease"] or doc["disease"] in disease.lower():
            score += 5
        if crop.lower() in doc["crop"] or doc["crop"] in crop.lower():
            score += 3
        if score > 0:
            scored.append((score, doc["text"]))

    scored.sort(reverse=True)
    return [text for _, text in scored[:top_k]]


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL RAG MODEL LOADERS
# ─────────────────────────────────────────────────────────────────────────────
_rag_state: dict = {}   # holds loaded model objects across requests

def _try_load_faiss():
    """Load FAISS index + document store + sentence-transformer embedder."""
    if "faiss" in _rag_state:
        return True
    faiss_path = os.path.join(RAG_MODEL_DIR, "faiss_index.bin")
    store_path = os.path.join(RAG_MODEL_DIR, "doc_store.pkl")
    if not (os.path.exists(faiss_path) and os.path.exists(store_path)):
        return False
    try:
        import faiss, pickle
        from sentence_transformers import SentenceTransformer

        index     = faiss.read_index(faiss_path)
        with open(store_path, "rb") as f:
            doc_store = pickle.load(f)   # list of str docs

        # Optional custom embedder dir; fall back to MiniLM
        embedder_dir = os.path.join(RAG_MODEL_DIR, "embedder")
        embedder = SentenceTransformer(embedder_dir if os.path.isdir(embedder_dir) else "all-MiniLM-L6-v2")

        _rag_state["faiss"]     = index
        _rag_state["doc_store"] = doc_store
        _rag_state["embedder"]  = embedder
        logger.info("✅ FAISS RAG model loaded")
        return True
    except Exception as e:
        logger.warning(f"FAISS load failed: {e}")
        return False


def _faiss_retrieve(query_text: str, top_k: int = 3) -> List[str]:
    import numpy as np
    embedder  = _rag_state["embedder"]
    index     = _rag_state["faiss"]
    doc_store = _rag_state["doc_store"]
    q_vec = embedder.encode([query_text]).astype("float32")
    _, indices = index.search(q_vec, top_k)
    return [doc_store[i] for i in indices[0] if 0 <= i < len(doc_store)]


def _try_load_t5():
    """Load HuggingFace T5 for extractive QA."""
    if "t5" in _rag_state:
        return True
    config_path  = os.path.join(T5_MODEL_DIR, "config.json")
    if not os.path.exists(config_path):
        return False
    weight_files = [f for f in os.listdir(T5_MODEL_DIR)
                    if f.endswith((".bin", ".safetensors", ".ckpt"))]
    if not weight_files:
        logger.info("T5 config found but no weight files — using knowledge base")
        return False
    try:
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        tokenizer = T5Tokenizer.from_pretrained(T5_MODEL_DIR)
        model     = T5ForConditionalGeneration.from_pretrained(T5_MODEL_DIR)
        _rag_state["t5_model"]     = model
        _rag_state["t5_tokenizer"] = tokenizer
        logger.info("✅ T5 RAG model loaded")
        return True
    except Exception as e:
        logger.warning(f"T5 load failed: {e}")
        return False


def _run_t5(question: str, context: str) -> str:
    tokenizer = _rag_state["t5_tokenizer"]
    model     = _rag_state["t5_model"]
    input_text = f"question: {question} context: {context}"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    outputs = model.generate(inputs["input_ids"], max_new_tokens=200, num_beams=4, early_stopping=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def _try_load_pickle_rag():
    """Load any custom pickle RAG model."""
    if "pkl_rag" in _rag_state:
        return True
    for fname in ("model.pkl", "rag_model.pkl", "agrisense_rag.pkl"):
        pkl_path = os.path.join(RAG_MODEL_DIR, fname)
        if os.path.exists(pkl_path):
            try:
                import pickle
                with open(pkl_path, "rb") as f:
                    _rag_state["pkl_rag"] = pickle.load(f)
                logger.info(f"✅ Pickle RAG model loaded: {fname}")
                return True
            except Exception as e:
                logger.warning(f"Pickle RAG load failed ({fname}): {e}")
    return False


# ─────────────────────────────────────────────────────────────────────────────
# STRUCTURED RESPONSE BUILDER (no LLM — rule-based from retrieved context)
# ─────────────────────────────────────────────────────────────────────────────
def _parse_recommendations_from_context(context: str, disease: str, crop: str) -> dict:
    """
    Extract treatment, prevention and organic steps directly from retrieved text.
    Uses simple sentence-level heuristics — works well with the built-in KB
    and with T5/FAISS-retrieved passages.
    """
    sentences = re.split(r"(?<=[.!?])\s+", context)

    treatment, prevention, organic = [], [], []

    treatment_kws  = ["treatment", "apply", "fungicide", "bactericide", "spray", "copper", "mancozeb",
                      "chlorothalonil", "triazole", "strobilurin", "metalaxyl", "propiconazole"]
    prevention_kws = ["prevention", "prevent", "rotation", "resistant", "avoid", "remove", "scout",
                      "irrigation", "spacing", "destroy", "certified", "calibrate"]
    organic_kws    = ["organic", "neem", "copper sulfate", "bacillus", "trichoderma", "baking soda",
                      "garlic", "sulfur", "biological", "lime sulfur", "serenade"]

    for sent in sentences:
        s = sent.lower()
        if any(k in s for k in organic_kws):
            organic.append(sent.strip())
        elif any(k in s for k in treatment_kws):
            treatment.append(sent.strip())
        elif any(k in s for k in prevention_kws):
            prevention.append(sent.strip())

    # Ensure each list has at least some entries
    if not treatment:
        treatment = [f"Consult a certified agronomist for {disease} treatment options on {crop}."]
    if not prevention:
        prevention = ["Practice crop rotation; use certified disease-free seeds; maintain proper plant spacing."]
    if not organic:
        organic = ["Apply neem oil (5 ml/L) every 7-14 days as a broad-spectrum organic option."]

    # Trim to max 5 items each
    return {
        "treatment":  treatment[:5],
        "prevention": prevention[:5],
        "organic":    organic[:4],
    }


# ─────────────────────────────────────────────────────────────────────────────
# API ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@router.post(
    "/recommend",
    response_model=RecommendResult,
    summary="Get local-RAG-powered treatment recommendations",
)
async def get_recommendations(request: RecommendRequest):
    disease = request.disease.strip()
    crop    = (request.crop or "").strip() or "Unknown"
    query   = request.query

    try:
        model_version = "agrisense-kb-v1"
        rag_answer    = None

        # ── Step 1: Retrieve context ──────────────────────────────────────────
        if _try_load_faiss():
            search_text  = f"{disease} {crop} {query or ''}"
            retrieved    = _faiss_retrieve(search_text)
            model_version = "agrisense-faiss-v1"
            logger.info(f"FAISS retrieved {len(retrieved)} docs")
        else:
            retrieved = retrieve_from_knowledge_base(disease, crop, query)
            logger.info(f"KB retrieved {len(retrieved)} docs")

        context = "\n\n---\n\n".join(retrieved) if retrieved else \
                  f"General plant disease management for {disease} on {crop}."

        # ── Step 2: T5 QA (if query given and model available) ─────────────────
        if query and _try_load_t5():
            try:
                rag_answer    = _run_t5(query, context)
                model_version = "agrisense-t5-rag-v1"
                logger.info(f"T5 answer: {rag_answer[:80]}")
            except Exception as e:
                logger.warning(f"T5 inference failed: {e}")
                rag_answer = None

        # ── Step 3: Custom pickle model (optional extra inference) ─────────────
        if _try_load_pickle_rag() and not rag_answer and query:
            try:
                pkl_model = _rag_state["pkl_rag"]
                # Adapt the call below to your model's actual interface
                rag_answer = str(pkl_model.predict([query])[0])
                model_version = "agrisense-custom-rag-v1"
            except Exception as e:
                logger.warning(f"Pickle RAG inference failed: {e}")

        # ── Step 4: Build structured response from context ─────────────────────
        recs = _parse_recommendations_from_context(context, disease, crop)

        # Sanitise rag_answer
        if isinstance(rag_answer, str) and rag_answer.lower() in ("null", "none", ""):
            rag_answer = None

        logger.info(f"Recommendations done [{model_version}] for {disease}/{crop}")

        return RecommendResult(
            disease=disease,
            crop=crop,
            treatment=recs["treatment"],
            prevention=recs["prevention"],
            organic=recs["organic"],
            sources=["AgriSense Knowledge Base", "ICAR", "FAO"],
            rag_answer=rag_answer,
            model_version=model_version,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")
