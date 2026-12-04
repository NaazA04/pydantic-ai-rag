# Knowledge Assistant — Pydantic AI using RAG

An AI-powered chatbot built with **Pydantic AI**, **Groq**, **ChromaDB**, **Sentence Transformers**, and **Streamlit** that answers user questions using information retrieved from uploaded PDF and TXT documents.

---

## Tech Stack

- **Agent Framework:** Pydantic AI (`pydantic-ai-slim[groq]`)
- **LLM Provider:** Groq API (`openai/gpt-oss-120b` by default)
- **Vector Database:** ChromaDB (persistent local storage)
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Document Parsing:** PyPDF (`.pdf`) and UTF-8 text decoding (`.txt`)
- **Frontend:** Streamlit
- **Configuration:** `python-dotenv`

---

## Project Structure

```text
pydantic-ai-rag/
├── app.py               # Streamlit frontend (chat UI & sidebar document manager)
├── agent.py             # Pydantic AI agent configuration with Groq
├── rag.py               # RAG pipeline (retrieval + answer generation)
├── vector_store.py      # ChromaDB operations and Sentence Transformers embeddings
├── document_loader.py   # PDF/TXT text extraction and chunking
├── requirements.txt     # Project dependencies
├── .env.example         # Environment variable template
├── .gitignore           # Ignore .venv, .env, and local ChromaDB files
└── README.md            # Project documentation
```

---

## How the RAG Workflow Works

1. **Document Ingestion (`document_loader.py`):**
   - Users upload `.pdf` or `.txt` files from the Streamlit sidebar.
   - `extract_text()` extracts plain text using `pypdf` for PDFs or standard decoding for TXT files.
   - `chunk_text()` splits the text into overlapping chunks (800 characters with 150-character overlap) so context is preserved across boundaries.

2. **Embedding & Vector Storage (`vector_store.py`):**
   - Each chunk is converted into a dense vector embedding using `SentenceTransformer("all-MiniLM-L6-v2")`.
   - The text chunks, embeddings, and source filename metadata are stored in a local persistent **ChromaDB** collection (`./chroma_db`).

3. **Semantic Retrieval (`rag.py` -> `retrieve_context`):**
   - When the user asks a question, the question is converted into an embedding using the same Sentence Transformer model.
   - ChromaDB performs a cosine similarity search and returns the **top 4** most relevant chunks.

4. **Answer Generation (`agent.py` & `rag.py` -> `generate_answer`):**
   - The retrieved chunks and the user's question are formatted into a prompt and passed to the **Pydantic AI** `Agent` configured with `GroqModel`.
   - The agent is instructed to answer **only** from the retrieved context. If the answer is not in the documents, it clearly states that it could not find the answer in the provided documents.

5. **Display (`app.py`):**
   - Streamlit displays the generated answer along with the **source document names** used to answer the question.

---

## Setup & Running on macOS

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.
