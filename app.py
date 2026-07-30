import streamlit as st

from rag_engine import answer_question, initialize_rag
from vector_store import build_vector_store

import os

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Academic RAG Engine",
    page_icon="📚",
    layout="wide"
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.header("📚 About")

    st.write("""
This is an AI-powered Academic RAG (Retrieval-Augmented Generation) Assistant.

### 🚀 Built With

- Streamlit
- LangChain
- ChromaDB
- Sentence Transformers
- Groq LLM

Ask questions about your uploaded academic notes, textbooks, or PDFs.
""")

# --------------------------------------------------
# Main Title
# --------------------------------------------------

st.title("📚 Academic RAG Engine")

st.caption(
    "Ask questions about your academic PDFs using Retrieval-Augmented Generation (RAG)."
)

st.markdown(
    """
Ask questions about your academic notes, textbooks, or PDFs.

Powered by **LangChain + ChromaDB + Groq**.
"""
)


# --------------------------------------------------
# PDF Upload
# --------------------------------------------------

st.subheader("📂 Upload a PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("📥 Process PDF", use_container_width=True):

        try:

            os.makedirs("uploads", exist_ok=True)

            pdf_path = "uploads/current_document.pdf"

            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("Creating embeddings..."):

                build_vector_store(pdf_path)

                initialize_rag()

            st.success("✅ PDF processed successfully!")

            st.info("You can now ask questions about the uploaded PDF.")

        except Exception as e:

            st.error("❌ Failed to process the PDF.")

            st.exception(e)

st.markdown("---")


# --------------------------------------------------
# Question Input
# --------------------------------------------------

question = st.text_area(
    "Ask your question:",
    height=120,
    placeholder="Example: What are the advantages of NumPy over Python lists?"
)

# --------------------------------------------------
# Buttons
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    ask = st.button("🔍 Ask Question", use_container_width=True)

with col2:
    clear = st.button("🗑️ Clear", use_container_width=True)

# --------------------------------------------------
# Clear Button
# --------------------------------------------------

if clear:
    st.rerun()

# --------------------------------------------------
# Ask Question
# --------------------------------------------------

if ask:

    if question.strip() == "":
        st.warning("⚠️ Please enter a question.")

    else:

        with st.spinner("🔎 Searching your documents..."):

            try:

                result = answer_question(question)

                st.subheader("📖 Answer")

                st.info(result["answer"])

                st.subheader("📄 Source Pages")

                if result["pages"]:
                    st.success(", ".join(result["pages"]))
                else:
                    st.warning("No source pages found.")

            except Exception as e:

                st.error("❌ Something went wrong while generating the answer.")

                st.exception(e)

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Built with ❤️ using Streamlit, LangChain, ChromaDB, and Groq."
)