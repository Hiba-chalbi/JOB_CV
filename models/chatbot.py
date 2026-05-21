# models/chatbot.py
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
from utils.groq_key_manager import key_manager
from utils.pdf_loader import load_pdf_as_text

load_dotenv()

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

def make_llm():
    return ChatGroq(
        groq_api_key=key_manager.get_current_key(),
        model_name="llama-3.3-70b-versatile",
        temperature=0.2
    )

class HRChatbot:
    def __init__(self, cv_vector_store=None, jd_vector_store=None):
        print("Initialisation du chatbot RH...")
        self.chat_history = []
        self._load_from_disk()
        print("Chatbot RH prêt.")

    def _load_from_disk(self):
        if os.path.exists("./data/cvs_chroma"):
            try:
                print("Chargement de tous les CVs depuis ChromaDB...")
                self.cv_vector_store = Chroma(
                    persist_directory="./data/cvs_chroma",
                    embedding_function=get_embeddings(),
                    collection_name="cvs"
                )
                self.retriever = self.cv_vector_store.as_retriever(
                    search_kwargs={"k": 5}
                )
                result = self.cv_vector_store.get()
                all_cvs = set(
                    m.get("cv_name") for m in result["metadatas"]
                    if m and m.get("cv_name")
                )
                print(f"Chatbot a accès à {len(all_cvs)} CV(s) : {all_cvs}")
            except Exception as e:
                print(f"Erreur chargement ChromaDB : {e}")
                self.cv_vector_store = None
                self.retriever = None
        else:
            self.cv_vector_store = None
            self.retriever = None
            print("Aucune base ChromaDB disponible.")

    def reload(self):
        print("Rechargement du chatbot avec les nouveaux CVs...")
        self._load_from_disk()

    def _get_jd_text(self):
        """Charge le texte de la Job Description depuis le disque"""
        jd_path = "./data/tmp/job_description.pdf"
        print(f"Recherche JD : {os.path.abspath(jd_path)} — existe : {os.path.exists(jd_path)}")
        if os.path.exists(jd_path):
            try:
                return load_pdf_as_text(jd_path)[:2000]
            except Exception as e:
                print(f"Erreur lecture JD : {e}")
        return ""

    async def _invoke_with_fallback(self, chain_builder, params):
        last_error = None
        for key in key_manager.get_working_key():
            try:
                chain = chain_builder(key)
                return await chain.ainvoke(params)
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    print(f"Rate limit détecté, rotation de clé...")
                    last_error = e
                    continue
                raise
        raise Exception(f"Toutes les clés Groq sont épuisées. Dernière erreur : {last_error}")

    async def get_response(self, query: str, scoring_results: list = None) -> dict:
        self._load_from_disk()

        # ✅ Charger la JD depuis le disque
        jd_context = self._get_jd_text()

        if self.retriever is None:
            def chain_builder_no_cv(key):
                llm = ChatGroq(
                    groq_api_key=key,
                    model_name="llama-3.3-70b-versatile",
                    temperature=0.2
                )
                prompt = ChatPromptTemplate.from_messages([
                    ("system", """Tu es un assistant RH expert.
Aucun CV n'est disponible dans la base pour le moment.
Réponds aux questions générales sur le recrutement."""),
                    ("human", "{question}"),
                ])
                return prompt | llm | StrOutputParser()

            result = await self._invoke_with_fallback(
                chain_builder_no_cv,
                {"question": query}
            )
            return {"answer": result, "sources": [], "candidates_mentionnes": []}

        # Enrichir avec scoring
        enriched_query = query
        if scoring_results:
            scores_context = "\n".join([
                f"- {r['cv_name']}: score {r['score_final']}% (rang #{r['rang']})"
                for r in scoring_results[:10]
            ])
            enriched_query = f"{query}\n\n[Résultats scoring disponibles:\n{scores_context}]"

        # Récupérer TOUS les documents de ChromaDB
        try:
            all_docs_result = self.cv_vector_store.get()
            all_docs_texts = []
            all_docs_meta = []

            if all_docs_result and "documents" in all_docs_result:
                for i, text in enumerate(all_docs_result["documents"]):
                    meta = all_docs_result["metadatas"][i] if all_docs_result["metadatas"] else {}
                    all_docs_texts.append(text)
                    all_docs_meta.append(meta)

            semantic_docs = self.retriever.invoke(enriched_query)

            query_lower = query.lower()
            name_docs = []
            seen_content = set(d.page_content[:100] for d in semantic_docs)

            # ✅ Filtre les mots parasites dans les noms de fichiers
            MOTS_A_IGNORER = {"cv", "1", "2", "3", "4", "5"}

            for i, text in enumerate(all_docs_texts):
                meta = all_docs_meta[i]
                cv_name = meta.get("cv_name", "").lower()
                cv_words = [
                    w for w in cv_name
                    .replace(".pdf", "")
                    .replace("(", "")
                    .replace(")", "")
                    .replace("_", " ")
                    .split()
                    if w not in MOTS_A_IGNORER and len(w) > 2
                ]

                if any(word in query_lower for word in cv_words):
                    if text[:100] not in seen_content:
                        doc = Document(page_content=text, metadata=meta)
                        name_docs.append(doc)
                        seen_content.add(text[:100])

            docs = semantic_docs + name_docs[:5]

        except Exception as e:
            print(f"Erreur recherche : {e}")
            docs = self.retriever.invoke(enriched_query)

        context = "\n\n".join([
            f"[{doc.metadata.get('cv_name', 'Document')} - page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in docs
        ])

        all_cvs_in_db = set(
            m.get("cv_name") for m in all_docs_meta
            if m and m.get("cv_name")
        ) if all_docs_meta else set()

        history_text = ""
        for msg in self.chat_history[-6:]:
            if isinstance(msg, HumanMessage):
                history_text += f"RH: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_text += f"Assistant: {msg.content}\n"

        def chain_builder(key):
            llm = ChatGroq(
                groq_api_key=key,
                model_name="llama-3.3-70b-versatile",
                temperature=0.2
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", """Tu es un assistant RH expert.
Tu as accès à TOUS ces CVs dans ta base de données : {all_cvs}

JOB DESCRIPTION DU POSTE :
{jd_context}

Historique de conversation:
{history}

Extraits pertinents des CVs:
{context}

RÈGLES IMPORTANTES :
- Tu connais TOUS les CVs listés dans "all_cvs"
- Utilise la JOB DESCRIPTION pour évaluer et comparer les candidats
- Quand on te demande le meilleur candidat, compare les CVs par rapport à la JD
- Utilise les extraits fournis pour répondre avec précision
- Cite toujours le nom du CV source
- Sois objectif et professionnel
- Si un CV est dans "all_cvs" mais pas dans les extraits,
  dis que tu as le CV mais que cette info précise n'est pas dans les extraits"""),
                ("human", "{question}"),
            ])
            return prompt | llm | StrOutputParser()

        result = await self._invoke_with_fallback(chain_builder, {
            "question": enriched_query,
            "context": context,
            "history": history_text,
            "all_cvs": str(list(all_cvs_in_db)),
            "jd_context": jd_context
        })

        self.chat_history.append(HumanMessage(content=query))
        self.chat_history.append(AIMessage(content=result))

        sources = []
        candidates = set()
        for doc in docs:
            if hasattr(doc, "metadata"):
                cv_name = doc.metadata.get("cv_name", "")
                page = doc.metadata.get("page", "")
                if cv_name:
                    candidates.add(cv_name)
                    label = f"{cv_name} (page {int(page)+1})" if page != "" else cv_name
                    sources.append(label)

        return {
            "answer": result,
            "sources": list(set(sources)),
            "candidates_mentionnes": list(candidates)
        }

    def reset_memory(self):
        self.chat_history = []
        print("Mémoire réinitialisée.")