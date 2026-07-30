import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def ingest_document(pdf_path):
    """
    Load a PDF and split it into chunks.
    Returns a list of LangChain Document chunks.
    """

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"{pdf_path} not found.")

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )

    chunks = splitter.split_documents(pages)

    return chunks