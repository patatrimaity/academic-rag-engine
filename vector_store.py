import os
import shutil

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from ingest import ingest_document


def build_vector_store(pdf_path):

    db_path = "./chroma_db"

    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    chunks = ingest_document(pdf_path)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )

    return True