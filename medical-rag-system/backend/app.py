import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Medical Report RAG API")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def root():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse(
        status_code=503,
        content={
            "message": "Frontend is not available. Ensure medical-rag-system/frontend/index.html exists."
        },
    )


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    try:
        # Lazy-load heavy dependencies to avoid startup failures when OCR models are unavailable.
        from backend.extraction.lab_parser import extract_parameters
        from backend.ocr.ocr_engine import ocr_image, ocr_pdf
        from backend.rag.generator import generate_explanation

        os.makedirs("temp", exist_ok=True)
        path = os.path.join("temp", file.filename)

        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # OCR
        if file.filename.lower().endswith(".pdf"):
            text = ocr_pdf(path)
        else:
            text = ocr_image(path)

        print("\n===== OCR TEXT START =====")
        print(text[:1500])
        print("===== OCR TEXT END =====\n")

        # Extraction
        params = extract_parameters(text)

        # Explanation
        explanation = generate_explanation(text, params)

        return {
            "parameters": params,
            "explanation": explanation,
            "disclaimer": "AI-generated. Consult doctor.",
        }

    except Exception as e:
        print("ANALYZE ERROR:", e)
        return {"error": str(e)}
