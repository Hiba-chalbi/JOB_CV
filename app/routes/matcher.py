# app/routes/matcher.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
import os
from models.matcher import CVJobMatcher

router = APIRouter(tags=["matching"])
matcher_instance = CVJobMatcher()

@router.post("/upload-job", summary="1. Charger la Job Description (PDF)")
async def upload_job_description(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Le fichier doit être un PDF")

    os.makedirs("./data/tmp", exist_ok=True)
    jd_path = "./data/tmp/job_description.pdf"

    content = await file.read()
    with open(jd_path, "wb") as f:
        f.write(content)

    try:
        matcher_instance.load_job_description(jd_path, file.filename)
        return {
            "message": "Job Description chargée avec succès",
            "filename": file.filename,
            "prochaine_etape": "POST /api/upload-cvs"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload-cvs", summary="2. Charger les CVs (un ou plusieurs PDFs)")
async def upload_cvs(
    file1: UploadFile = File(...),
    file2: UploadFile = File(None),
    file3: UploadFile = File(None),
    file4: UploadFile = File(None),
    file5: UploadFile = File(None),
):
    all_files = [f for f in [file1, file2, file3, file4, file5] if f is not None and f.filename]

    for f in all_files:
        if not f.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"'{f.filename}' n'est pas un PDF")

    os.makedirs("./data/tmp/cvs", exist_ok=True)
    cv_paths_map = {}

    for uploaded_file in all_files:
        cv_path = f"./data/tmp/cvs/{uploaded_file.filename}"
        content = await uploaded_file.read()
        with open(cv_path, "wb") as f:
            f.write(content)
        cv_paths_map[uploaded_file.filename] = cv_path

    try:
        matcher_instance.load_cvs(cv_paths_map)

        # ✅ Recharger le chatbot avec les nouveaux CVs (sans le mettre à None)
        import app.routes.chatbot as chatbot_routes
        from models.chatbot import HRChatbot
        chatbot_routes.chatbot_instance = HRChatbot()

        return {
            "message": f"{len(all_files)} CV(s) chargé(s)",
            "cvs": list(cv_paths_map.keys()),
            "prochaine_etape": "POST /api/score"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/score", summary="3. Lancer le scoring de tous les CVs")
async def score_cvs():
    if not matcher_instance.jd_text:
        raise HTTPException(status_code=400, detail="Chargez d'abord la Job Description via POST /api/upload-job")
    if not matcher_instance.cv_files:
        raise HTTPException(status_code=400, detail="Chargez d'abord les CVs via POST /api/upload-cvs")

    try:
        results = matcher_instance.score_all_cvs()
        summary = matcher_instance.get_summary()
        return {"message": "Scoring terminé", "resume": summary, "classement": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/results", summary="4. Voir les résultats du dernier scoring")
async def get_results():
    if not matcher_instance.results:
        raise HTTPException(status_code=404, detail="Aucun résultat. Lancez d'abord POST /api/score")
    return {"resume": matcher_instance.get_summary(), "classement": matcher_instance.results}