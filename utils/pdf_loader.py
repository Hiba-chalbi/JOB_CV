# utils/pdf_loader.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
import shutil
from dotenv import load_dotenv

load_dotenv()

_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        print("Chargement du modèle MinLM...")
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
        print("Modèle MinLM prêt.")
    return _embeddings


def load_pdf_as_text(pdf_path: str) -> str:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return "\n".join([doc.page_content for doc in documents])


def get_all_cvs_in_db() -> list:
    """Retourne la liste de tous les CVs déjà dans ChromaDB"""
    db_directory = "./data/cvs_chroma"
    if not os.path.exists(db_directory):
        return []
    try:
        store = Chroma(
            persist_directory=db_directory,
            embedding_function=get_embeddings(),
            collection_name="cvs"
        )
        result = store.get()
        if result and "metadatas" in result:
            cvs = set(
                m.get("cv_name") for m in result["metadatas"]
                if m and m.get("cv_name")
            )
            return list(cvs)
    except Exception:
        pass
    return []


def load_and_index_cvs(cv_paths: list, collection_name: str = "cvs") -> Chroma:
    print(f"Indexation de {len(cv_paths)} CV(s)...")

    db_directory = f"./data/{collection_name}_chroma"
    embeddings = get_embeddings()

    # Récupérer les CVs déjà dans la base
    existing_cvs = set()
    if os.path.exists(db_directory):
        try:
            existing_store = Chroma(
                persist_directory=db_directory,
                embedding_function=embeddings,
                collection_name=collection_name
            )
            result = existing_store.get()
            if result and "metadatas" in result:
                for meta in result["metadatas"]:
                    if meta and "cv_name" in meta:
                        existing_cvs.add(meta["cv_name"])
            print(f"CVs déjà dans la base : {existing_cvs}")
        except Exception:
            pass

    # Préparer les chunks uniquement pour les nouveaux CVs
    new_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    for pdf_path in cv_paths:
        cv_name = os.path.basename(pdf_path)

        if cv_name in existing_cvs:
            print(f"  {cv_name} → déjà dans la base, ignoré")
            continue

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        for doc in documents:
            doc.metadata["cv_name"] = cv_name
            doc.metadata["source"] = pdf_path
        chunks = text_splitter.split_documents(documents)
        new_chunks.extend(chunks)
        print(f"  {cv_name} → {len(chunks)} chunks ajoutés")

    # Créer ou mettre à jour la base
    if not os.path.exists(db_directory) or not existing_cvs:
        # Première fois
        os.makedirs(db_directory, exist_ok=True)
        if new_chunks:
            vector_store = Chroma.from_documents(
                documents=new_chunks,
                embedding=embeddings,
                persist_directory=db_directory,
                collection_name=collection_name
            )
            vector_store.persist()
        else:
            vector_store = Chroma(
                persist_directory=db_directory,
                embedding_function=embeddings,
                collection_name=collection_name
            )
    else:
        # Ajouter à la base existante
        vector_store = Chroma(
            persist_directory=db_directory,
            embedding_function=embeddings,
            collection_name=collection_name
        )
        if new_chunks:
            vector_store.add_documents(new_chunks)
            vector_store.persist()

    # Afficher tous les CVs dans la base
    all_result = vector_store.get()
    all_cvs = set(
        m.get("cv_name") for m in all_result["metadatas"]
        if m and m.get("cv_name")
    )
    print(f"Base ChromaDB contient maintenant : {all_cvs}")
    return vector_store


def load_and_index_job_description(jd_path: str) -> Chroma:
    print("Indexation de la Job Description...")
    loader = PyPDFLoader(jd_path)
    documents = loader.load()
    for doc in documents:
        doc.metadata["type"] = "job_description"

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    db_directory = "./data/jd_chroma"

    if os.path.exists(db_directory):
        shutil.rmtree(db_directory)

    os.makedirs(db_directory, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=db_directory,
        collection_name="job_description"
    )
    vector_store.persist()
    print(f"ChromaDB JD créée")
    return vector_store