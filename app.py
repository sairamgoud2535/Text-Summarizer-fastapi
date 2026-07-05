"""
FastAPI backend for the fine-tuned T5 summarizer.

Folder layout this expects:
    TEXT_SUMMARIZER/
    ├── app.py          <- this file
    ├── index.html
    ├── results/        <- your saved model (config.json, model.safetensors, etc.)
    └── requirements.txt

Run with (from inside TEXT_SUMMARIZER/):
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
"""

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import T5Tokenizer, T5ForConditionalGeneration
from fastapi.responses import FileResponse

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_PATH = "./results"        # your model files live directly in here
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="T5 Summarizer API")

# Dev-friendly CORS: index.html is opened as a plain file (file://) or via
# Live Server on a different port, so the browser needs this explicitly allowed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten this to your actual frontend origin later
    allow_methods=["*"],
    allow_headers=["*"],
)

tokenizer = None
model = None

@app.get("/")
def home():
    print("message Home route is working")
    return FileResponse("index.html")



@app.on_event("startup")
def load_model():
    """Load tokenizer and model once, at server startup, not per-request."""
    global tokenizer, model
    print(f"Loading model from '{MODEL_PATH}' onto {DEVICE}...")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()
    print("Model loaded.")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The text to summarize")
    max_length: int = Field(50, ge=10, le=512, description="Max token length of the generated summary")
    num_beams: int = Field(4, ge=1, le=8, description="Beam search width")


class SummarizeResponse(BaseModel):
    summary: str
    input_word_count: int
    summary_word_count: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    return {"status": "ok", "device": DEVICE, "model_loaded": model is not None}


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    try:
        inputs = tokenizer(
            request.text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        ).to(DEVICE)

        with torch.no_grad():
            output = model.generate(
                inputs["input_ids"],
                max_length=request.max_length,
                num_beams=request.num_beams,
                early_stopping=True,
            )

        summary = tokenizer.decode(output[0], skip_special_tokens=True)

        return SummarizeResponse(
            summary=summary,
            input_word_count=len(request.text.split()),
            summary_word_count=len(summary.split()),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")