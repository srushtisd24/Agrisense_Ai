AgriSense RAG Model — Place your model files here
===================================================

Drop the contents of your agrisense_RAG_model folder here.

Supported formats (auto-detected):
  1. FAISS + SentenceTransformer
       faiss_index.bin
       doc_store.pkl
       embedder/          ← optional, falls back to all-MiniLM-L6-v2

  2. HuggingFace saved model
       config.json        ← must exist
       pytorch_model.bin / model.safetensors
       tokenizer files

  3. Custom pickle
       model.pkl  OR  rag_model.pkl  OR  agrisense_rag.pkl

If none match, the system uses Claude AI automatically.
