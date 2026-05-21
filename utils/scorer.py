# utils/scorer.py
import numpy as np
import json
from sklearn.metrics.pairwise import cosine_similarity
from utils.pdf_loader import get_embeddings, load_pdf_as_text
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv
from utils.groq_key_manager import key_manager

load_dotenv()


def compute_semantic_score(cv_text: str, jd_text: str) -> float:
    embeddings = get_embeddings()
    cv_emb = np.array(embeddings.embed_query(cv_text[:4000])).reshape(1, -1)
    jd_emb = np.array(embeddings.embed_query(jd_text[:4000])).reshape(1, -1)
    score = cosine_similarity(cv_emb, jd_emb)[0][0]
    return float(np.clip(score, 0.0, 1.0))


def compute_llm_analysis(cv_text: str, jd_text: str, cv_name: str) -> dict:
    prompt = PromptTemplate(
        input_variables=["cv_text", "jd_text", "cv_name"],
        template="""Tu es un expert RH. Analyse la compatibilité entre ce CV et cette offre d'emploi.

OFFRE D'EMPLOI :
{jd_text}

CV ({cv_name}) :
{cv_text}

Réponds UNIQUEMENT en JSON valide, sans texte avant ou après :
{{
  "score_llm": <entier entre 0 et 100>,
  "points_forts": ["<point 1>", "<point 2>", "<point 3>"],
  "points_faibles": ["<lacune 1>", "<lacune 2>"],
  "recommandation": "<1-2 phrases de synthèse>"
}}"""
    )

    last_error = None
    for key in key_manager.get_working_key():
        try:
            llm = ChatGroq(
                groq_api_key=key,
                model_name="llama-3.3-70b-versatile",
                temperature=0.1
            )
            chain = prompt | llm
            result = chain.invoke({
                "cv_text": cv_text[:3000],
                "jd_text": jd_text[:2000],
                "cv_name": cv_name
            })

            content = result.content.strip()
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content.strip())

        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                print(f"Rate limit sur scorer, rotation de clé...")
                last_error = e
                continue
            # Erreur de parsing JSON → retourner fallback
            return {
                "score_llm": 50,
                "points_forts": ["Analyse indisponible"],
                "points_faibles": ["Erreur d'analyse"],
                "recommandation": f"Erreur LLM : {str(e)}"
            }

    return {
        "score_llm": 50,
        "points_forts": ["Analyse indisponible"],
        "points_faibles": ["Toutes les clés Groq épuisées"],
        "recommandation": f"Toutes les clés sont en rate limit : {last_error}"
    }


def score_cv(cv_path: str, jd_text: str, cv_name: str) -> dict:
    print(f"Scoring : {cv_name}")
    cv_text = load_pdf_as_text(cv_path)

    semantic = compute_semantic_score(cv_text, jd_text)
    semantic_pct = round(semantic * 100, 1)

    analysis = compute_llm_analysis(cv_text, jd_text, cv_name)
    score_llm = analysis.get("score_llm", semantic_pct)

    score_final = round(0.4 * semantic_pct + 0.6 * score_llm, 1)

    return {
        "cv_name": cv_name,
        "score_final": score_final,
        "score_semantique": semantic_pct,
        "score_llm": score_llm,
        "points_forts": analysis.get("points_forts", []),
        "points_faibles": analysis.get("points_faibles", []),
        "recommandation": analysis.get("recommandation", ""),
        "compatible": score_final >= 60
    }