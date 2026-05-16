#!/bin/bash
# AgriSense AI — Startup Script

echo "🌿 Starting AgriSense AI..."

# Check API key
if [ -z "$ANTHROPIC_API_KEY" ]; then
  if [ -f backend/.env ]; then
    export $(grep -v '^#' backend/.env | xargs)
  fi
fi

if [ -z "$ANTHROPIC_API_KEY" ] || [ "$ANTHROPIC_API_KEY" = "your_anthropic_api_key_here" ]; then
  echo "⚠️  WARNING: Set your ANTHROPIC_API_KEY in backend/.env or as environment variable"
fi

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r backend/requirements.txt -q

# Start backend (which also serves frontend)
echo "🚀 Starting server at http://localhost:8000"
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
