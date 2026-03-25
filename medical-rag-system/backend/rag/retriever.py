"""
Robust vector retriever for Medical RAG system.
Safe against:
- missing vectordb
- empty results
- LangChain failures
"""

import os

# ✅ NEW imports (future-proof)
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# -------------------------------------------------
# 🔹 GLOBALS
# -------------------------------------------------
VECTOR_DIR = "./vectordb"

retriever = None


# -------------------------------------------------
# 🔹 SAFE INITIALIZATION
# -------------------------------------------------
def _init_retriever():
    global retriever

    try:
        if not os.path.exists(VECTOR_DIR):
            print("⚠️ vectordb not found — using fallback context")
            retriever = None
            return

        print("🔄 Loading vector database...")

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectordb = Chroma(
            persist_directory=VECTOR_DIR,
            embedding_function=embeddings,
        )

        retriever = vectordb.as_retriever(search_kwargs={"k": 3})

        print("✅ Vector DB loaded")

    except Exception as e:
        print("🚨 Retriever init failed:", e)
        retriever = None


# Initialize at import time
_init_retriever()


# -------------------------------------------------
# 🔹 SAFE CONTEXT FETCH
# -------------------------------------------------
def get_context(query: str) -> str:
    """
    Safe context retrieval.

    NEVER crashes.
    ALWAYS returns usable text.
    """

    # 🔥 fallback if DB missing
    if retriever is None:
        return (
            "Hemoglobin carries oxygen in blood. "
            "WBC helps fight infection. "
            "Platelets help blood clot."
        )

    try:
        docs = retriever.invoke(query)

        if not docs:
            return "General blood test interpretation guidance."

        return "\n\n".join(d.page_content for d in docs)

    except Exception as e:
        print("🚨 Retriever error:", e)
        return (
            "Hemoglobin carries oxygen. "
            "WBC helps fight infection. "
            "Platelets help blood clot."
        )