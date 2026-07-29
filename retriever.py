import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def query_vector_store():
    db_path = "./chroma_db"

    # 1. Safety Check
    if not os.path.exists(db_path):
        print(f"Error: Vector store directory '{db_path}' not found. Run vector_store.py first!")
        return

    # 2. Load Embedding Model & ChromaDB
    print("Loading embedding model and persisted ChromaDB...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory=db_path,
        embedding_function=embeddings
    )

    # 3. Interactive Query Loop
    while True:
        user_query = input("\nEnter your query (or type 'exit' to quit): ").strip()
        if user_query.lower() in ['exit', 'quit']:
            print("Exiting retriever...")
            break
        
        if not user_query:
            continue

        print("\nPerforming search...")
        results = vector_store.similarity_search_with_relevance_scores(user_query, k=3)

        if not results:
            print("No relevant context found.")
            continue

        print("-" * 50)
        for idx, (doc, score) in enumerate(results, start=1):
            print(f"--- [Result {idx}] (Similarity Score: {score:.4f}) ---")
            print(f"Page: {doc.metadata.get('page', 'N/A')}")
            print(f"Content:\n{doc.page_content.strip()}\n")
        print("-" * 50)

if __name__ == "__main__":
    query_vector_store()