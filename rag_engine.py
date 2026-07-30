import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------------------------------------------------
# Load Vector Store
# ---------------------------------------------------------

def load_vector_store():

    db_path = "./chroma_db"

    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"'{db_path}' not found. Please upload and process a PDF first."
        )

    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    print("Loading ChromaDB...")

    vector_store = Chroma(
        persist_directory=db_path,
        embedding_function=embeddings
    )

    return vector_store


# ---------------------------------------------------------
# Load LLM
# ---------------------------------------------------------

def load_llm():

    print("Initializing Groq...")

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )

    return llm


# ---------------------------------------------------------
# Prompt
# ---------------------------------------------------------

def get_prompt():

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an academic assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context, say:

"I cannot find the answer in the provided document."

Context:
{context}
"""
        ),
        (
            "human",
            "{question}"
        )
    ])

    return prompt


# ---------------------------------------------------------
# Initialize Global Objects
# ---------------------------------------------------------

vector_store = None
llm = load_llm()
prompt = get_prompt()


def initialize_rag():
    """
    Reload the vector database.
    Call this after creating a new ChromaDB.
    """
    global vector_store
    vector_store = load_vector_store()


# ---------------------------------------------------------
# Load Database (Only If It Exists)
# ---------------------------------------------------------

try:
    initialize_rag()
except FileNotFoundError:
    print("No vector database found. Waiting for PDF upload...")
    vector_store = None


# ---------------------------------------------------------
# Answer Questions
# ---------------------------------------------------------

def answer_question(question):

    global vector_store

    if vector_store is None:
        return {
            "answer": "Please upload and process a PDF first.",
            "pages": []
        }

    results = vector_store.similarity_search_with_relevance_scores(
        question,
        k=3
    )

    if not results:
        return {
            "answer": "No relevant information found.",
            "pages": []
        }

    context = "\n\n--------------------\n\n".join(
        [doc.page_content for doc, score in results]
    )

    messages = prompt.format_messages(
        context=context,
        question=question
    )

    try:

        response = llm.invoke(messages)

        pages = sorted(
            list(
                set(
                    [
                        str(doc.metadata.get("page", "N/A"))
                        for doc, score in results
                    ]
                )
            )
        )

        return {
            "answer": response.content,
            "pages": pages
        }

    except Exception as e:

        return {
            "answer": f"Error while calling Groq:\n{e}",
            "pages": []
        }