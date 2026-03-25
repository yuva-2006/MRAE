import requests
import xml.etree.ElementTree as ET
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


LAB_TERMS = [
    "hemoglobin",
    "white blood cell count",
    "platelet count",
    "blood glucose",
    "creatinine",
    "bilirubin",
    "cholesterol",
    "TSH",
    "complete blood count",
    "liver function test",
]


# -------------------------------------------------
# 🔹 HTML CLEANER
# -------------------------------------------------
def clean_html(text: str) -> str:
    return re.sub(r"<.*?>", "", text or "").strip()


# -------------------------------------------------
# 🔹 FETCH MEDLINEPLUS DATA
# -------------------------------------------------
def fetch_medlineplus(term: str):
    url = "https://wsearch.nlm.nih.gov/ws/query"
    params = {"db": "healthTopics", "term": term, "retmax": 5}

    response = requests.get(url, params=params, timeout=30)
    root = ET.fromstring(response.content)

    docs = []

    for doc in root.findall(".//document"):
        summary = ""

        for content in doc.findall("content"):
            if content.attrib.get("name") == "FullSummary":
                summary = clean_html(
                    ET.tostring(content, encoding="unicode")
                )

        if summary:
            docs.append(Document(page_content=summary))

    return docs


# -------------------------------------------------
# 🔹 BUILD VECTOR DATABASE
# -------------------------------------------------
def build_vectordb():
    all_docs = []

    for term in LAB_TERMS:
        print("Fetching:", term)
        all_docs.extend(fetch_medlineplus(term))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
    )

    chunks = splitter.split_documents(all_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="./vectordb",
    )

    # NOTE: modern Chroma auto-persists, but keeping for safety
    vectordb.persist()

    print("✅ Vector DB built!")


# -------------------------------------------------
# 🔹 ENTRY POINT
# -------------------------------------------------
if __name__ == "__main__":
    build_vectordb()
