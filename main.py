# main.py
import uvicorn
import os

if __name__ == "__main__":
    os.makedirs("./data/tmp/cvs", exist_ok=True)

    print("=" * 50)
    print("  CV Job Matcher — Démarrage")
    print("  Doc : http://localhost:8000/docs")
    print("=" * 50)

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )