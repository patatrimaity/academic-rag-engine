import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def build_vector_store():
    pdf_path = "sample.pdf"
    
    # 1. Safety Check
    if not os.path.exists(pdf_path):
        print(f"Error: Could not find '{pdf_path}'. Please add it to your folder.")
        return

    # 2. Load the PDF
    print("Loading PDF document...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # 3. Semantic Text Chunking (500 chars, 50 overlap)
    print("Chunking text into semantic pieces...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )
    chunks = text_splitter.split_documents(pages)
    print(f"Total Chunks Created: {len(chunks)}")

    # 4. Initialize Embedding Model (Free, local HuggingFace model)
    print("Initializing embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 5. Create & Persist Chroma Vector Store
    db_path = "./chroma_db"
    print("Storing vectors in ChromaDB...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path
    )

    print("Success! Vector Database created and saved at './chroma_db'")

if __name__ == "__main__":
    build_vector_store()