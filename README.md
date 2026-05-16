# AgriSense AI

Plant Disease Detection, Crop Forecasting & AI Recommendations — **fully local, no external API required**.

## Architecture

| Feature | Model |
|---|---|
| Disease Detection | CNN (`models/crop_disease_model.h5`) |
| Crop Forecasting | LSTM / sklearn / PyTorch (`models/agrisense_lstm_model.h5` or `forecast_model.pkl` or `forecast_model.pt`) |
| RAG Recommendations | FAISS + SentenceTransformer, T5, or custom pickle (`models/agrisense_RAG_model/`) |

All features include deterministic fallbacks so the app works even without model files.

## Quick Start

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Then open http://localhost:8000

## Drop in your models

### Forecast model (pick one)
```
backend/models/agrisense_lstm_model.h5     ← Keras LSTM  (highest priority)
backend/models/forecast_model.pkl          ← scikit-learn / XGBoost pickle
backend/models/forecast_model.pt           ← PyTorch model
```

If none are present, a seasonal heuristic is used automatically.

### Recommendation / RAG model (pick one)
```
backend/models/agrisense_RAG_model/
  faiss_index.bin + doc_store.pkl          ← FAISS (highest priority)
  agrisense_RAG_model/config.json + weights← HuggingFace T5
  model.pkl / rag_model.pkl                ← custom pickle
```

If none are present, the built-in keyword knowledge base is used.

### Disease Detection CNN
```
backend/models/crop_disease_model.h5
```

## Adapting inference to your model

Edit `_run_model_inference()` in `routers/forecast.py` to match your model's
input shape and output format.

Edit `_parse_recommendations_from_context()` in `routers/recommend.py` if
your RAG model returns structured data directly.

## API Docs

Swagger UI: http://localhost:8000/docs
