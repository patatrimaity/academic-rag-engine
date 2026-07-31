# 📚 Academic RAG Engine

An AI-powered Question Answering System that allows users to upload academic PDFs and ask natural language questions using Retrieval-Augmented Generation (RAG).

Built with **LangChain**, **ChromaDB**, **Groq LLM**, and **Streamlit**.

---

## 🚀 Features

- 📄 Upload academic PDF documents
- ✂️ Automatic PDF text extraction and chunking
- 🧠 Semantic search using HuggingFace embeddings
- 🗂️ ChromaDB vector database for document retrieval
- 🤖 Groq Llama 3.3 LLM for answer generation
- 📖 Displays source page numbers for retrieved answers
- 🌐 Interactive Streamlit web interface

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- HuggingFace Embeddings (all-MiniLM-L6-v2)
- Groq Llama 3.3-70B
- PyPDFLoader

---

## 📂 Project Structure

```
academic-rag-engine/
│
├── app.py
├── ingest.py
├── vector_store.py
├── rag_engine.py
├── rag_chain.py
├── retriever.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/patatrimaity/academic-rag-engine.git
cd academic-rag-engine
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Run the application

```bash
streamlit run app.py
```

---

## 📖 How It Works

1. Upload an academic PDF.
2. The PDF is converted into text.
3. The text is split into smaller chunks.
4. Each chunk is converted into vector embeddings.
5. ChromaDB stores the embeddings.
6. User questions are converted into embeddings.
7. Similar chunks are retrieved using semantic search.
8. The retrieved context is sent to the Groq LLM.
9. The LLM generates an answer along with source page references.

---

## 📌 Current Limitation

Currently, replacing an uploaded PDF during the same application session may require restarting the application. This is due to local SQLite file locking behavior used by ChromaDB on Windows during development.

---

## 🚀 Future Improvements

- Multiple PDF support
- Chat history
- Conversation memory
- Hybrid keyword + semantic search
- PDF text highlighting
- Docker deployment
- User authentication

---

## 👨‍💻 Author

**Patatri Maity**

Computer Science Engineering Student


Working Version : https://academic-rag-engine-rdw9e3g4kgfcxyxijjoz6j.streamlit.app/
