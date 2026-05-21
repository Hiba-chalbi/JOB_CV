# models/matcher.py
import os
from utils.pdf_loader import load_pdf_as_text, load_and_index_cvs, load_and_index_job_description
from utils.scorer import score_cv


class CVJobMatcher:
    def __init__(self):
        self.jd_text = None
        self.jd_vector_store = None
        self.cv_vector_store = None
        self.cv_files = {}
        self.results = []
        print("CVJobMatcher initialisé.")

    def load_job_description(self, jd_path: str, jd_filename: str):
        self.jd_text = load_pdf_as_text(jd_path)
        self.jd_vector_store = load_and_index_job_description(jd_path)
        self.results = []
        print(f"JD chargée : {len(self.jd_text)} caractères.")

    def load_cvs(self, cv_paths_map: dict):
        self.cv_files = cv_paths_map
        paths = list(cv_paths_map.values())
        self.cv_vector_store = load_and_index_cvs(paths)
        self.results = []
        print(f"{len(paths)} CV(s) indexés.")

    def score_all_cvs(self) -> list:
        if not self.jd_text:
            raise ValueError("Job Description non chargée.")
        if not self.cv_files:
            raise ValueError("Aucun CV chargé.")

        all_results = []
        for cv_name, cv_path in self.cv_files.items():
            result = score_cv(cv_path, self.jd_text, cv_name)
            all_results.append(result)

        all_results.sort(key=lambda x: x["score_final"], reverse=True)
        for i, result in enumerate(all_results):
            result["rang"] = i + 1

        self.results = all_results
        return all_results

    def get_summary(self) -> dict:
        if not self.results:
            return {"message": "Aucun scoring effectué."}
        scores = [r["score_final"] for r in self.results]
        return {
            "nombre_cvs": len(self.results),
            "score_moyen": round(sum(scores) / len(scores), 1),
            "score_max": max(scores),
            "score_min": min(scores),
            "nombre_compatibles": sum(1 for r in self.results if r["compatible"]),
            "meilleur_candidat": self.results[0]["cv_name"]
        }