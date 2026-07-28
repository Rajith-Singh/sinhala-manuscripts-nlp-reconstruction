from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
import uvicorn

# Load environment variables from a local .env file (if present) before
# anything reads os.environ (e.g. LLMRefiner's provider/API key config).
from dotenv import load_dotenv
load_dotenv()

# Import the analyzer
from sinhala_nlp.pipeline import SinhalaNLPAnalyzer

app = FastAPI(title="Sinhala NLP API", version="1.0")

# Allow CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/editor",
    StaticFiles(directory=Path(__file__).parent / "frontend", html=True),
    name="editor",
)

# Create analyzer – initialization runs inside the worker via startup event
analyzer = SinhalaNLPAnalyzer()

@app.on_event("startup")
async def startup_event():
    """Initialize all models inside the actual worker process."""
    if not analyzer.is_initialized:
        analyzer.initialize()

class TextInput(BaseModel):
    text: str

class MaskedInput(BaseModel):
    text_with_mask: str
    top_k: int = 5

class RealtimeInput(BaseModel):
    text: str
    top_k_words: int = 5

@app.post("/analyze", summary="Run full Sinhala NLP pipeline")
def analyze_endpoint(payload: TextInput):
    try:
        result = analyzer.analyze(payload.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/segment", summary="Character segmentation and tokenization")
def segment_endpoint(payload: TextInput):
    try:
        normalized, tokens = analyzer.segment_text(payload.text)
        return {"normalized_text": normalized, "segmented_tokens": tokens}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/mlm", summary="Masked word prediction (MLM)")
def mlm_endpoint(payload: MaskedInput):
    try:
        predictions = analyzer.word_mlm.predict_masked_words(payload.text_with_mask, top_k=payload.top_k)
        return {"predictions": predictions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/realtime", summary="Real-time segmentation + next-word prediction (low latency)")
def realtime_endpoint(payload: RealtimeInput):
    """
    Lightweight endpoint intended to be called on every keystroke while a
    user types unspaced Sinhala text. Skips keyword extraction, POS/morph
    tagging, and LLM refinement to stay fast for interactive use.
    """
    try:
        result = analyzer.predict_realtime(
            payload.text,
            top_k_words=payload.top_k_words,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/keywords", summary="Keyword extraction and dictionary lookup")
def keywords_endpoint(payload: TextInput):
    try:
        keywords = analyzer.extract_keywords(payload.text)
        return {"keywords": keywords}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/pos", summary="POS tagging and morphological analysis")
def pos_endpoint(payload: TextInput):
    try:
        tags = analyzer.tag_morphology(payload.text)
        return {"morpho_tags": tags}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", summary="Model load status")
def health_check():
    return {
        "is_initialized": analyzer.is_initialized,
        "mlm_loaded": getattr(analyzer.word_mlm, 'is_loaded', False) if analyzer.word_mlm else False,
        "mlm_mask_token": getattr(analyzer.word_mlm, 'mask_token', None) if analyzer.word_mlm else None,
        "trie_loaded": analyzer.trie is not None,
        "pos_tagger_loaded": analyzer.pos_tagger is not None,
    }

if __name__ == "__main__":
    # Health check endpoint
    @app.get("/", summary="Health check")
    def health_check():
        return {"status": "OK", "message": "Sinhala NLP API is running"}

    # Run with: uvicorn app:app --host 0.0.0.0 --port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
