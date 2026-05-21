# app/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.routes.matcher import router as matcher_router
from app.routes.chatbot import router as chatbot_router
import os

app = FastAPI(
    title="CV Job Matcher API",
    description="""
## API de Matching CV / Offre d'Emploi

### Ordre d'utilisation :
1. POST /api/upload-job  → Charger la Job Description (PDF)
2. POST /api/upload-cvs  → Charger les CVs (PDFs)
3. POST /api/score       → Lancer le scoring
4. POST /api/ask         → Poser des questions au chatbot RH
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(matcher_router, prefix="/api")
app.include_router(chatbot_router, prefix="/api")

# Servir l'interface web
if os.path.exists("./static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("./static/index.html")