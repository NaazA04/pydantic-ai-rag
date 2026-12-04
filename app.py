"""Streamlit frontend for Knowledge Assistant (Pydantic AI + RAG)."""

import streamlit as st

from document_loader import chunk_text, extract_text
from rag import answer_question
from vector_store import VectorStore

st.set_page_config(
    page_title="Knowledge Assistant",
    page_icon="📚",
    layout="wide",
)

# Minimal, clean styling with an off-white background and subtle slate accent
st.markdown(
    """
    <style>
        .stApp {
            background-color: #f8f9f7;
            color: #1f2933;
        }
        [data-testid="stSidebar"] {
            background-color: #f0f2ef;
            border-right: 1px solid #dde2dc;
        }
        .app-title {
            font-size: 2rem;
            font-weight: 600;
            color: #1f2933;
            margin-bottom: 0.15rem;
        }
        .app-subtitle {
            font-size: 1rem;
            color: #52606d;
            margin-bottom: 1.25rem;
        }
        .source-list {
            font-size: 0.85rem;
            color: #3e4c59;
            margin-top: 0.5rem;
            padding-top: 0.4rem;
            border-top: 1px solid #e4e7eb;
        }
        .stButton > button {
            border-radius: 6px;
            border: 1px solid #cbd2d9;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def get_vector_store() -> VectorStore:
    """Initialize and cache the ChromaDB vector store and embedding model."""
    return VectorStore()


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sidebar(vector_store: VectorStore) -> None:
    """Render the sidebar for document upload and knowledge base management."""
    with st.sidebar:
        st.header("Knowledge Base")
        st.caption("Upload PDF or TXT files to add them to your local knowledge base.")

        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )

        if st.button("Process & Add Documents", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please select at least one PDF or TXT file first.")
            else:
                for uploaded_file in uploaded_files:
                    status_box = st.empty()
                    try:
                        with st.spinner(f"Processing {uploaded_file.name}..."):
                            status_box.info(f"Extracting text from '{uploaded_file.name}'...")
                            text = extract_text(uploaded_file, uploaded_file.name)

                            status_box.info(f"Chunking text from '{uploaded_file.name}'...")
                            chunks = chunk_text(text)

                            status_box.info(
                                f"Generating embeddings and storing {len(chunks)} chunks..."
                            )
                            stored_count = vector_store.add_document(
                                uploaded_file.name, chunks
                            )
                        status_box.empty()
                        st.success(
                            f"Added '{uploaded_file.name}' ({stored_count} chunks)."
                        )
                    except ValueError as err:
                        status_box.empty()
                        st.error(str(err))
                    except Exception as err:
                        status_box.empty()
                        st.error(f"Unexpected error processing '{uploaded_file.name}': {err}")

        st.divider()
        st.subheader("Stored Documents")

        docs = vector_store.list_documents()
        if not docs:
            st.caption("No documents added yet.")
        else:
            for doc_name, chunk_count in docs.items():
                st.markdown(f"- **{doc_name}** ({chunk_count} chunks)")

            if st.button("Clear Knowledge Base", use_container_width=True):
                vector_store.clear()
                st.success("Knowledge base cleared.")
                st.rerun()


def main() -> None:
    """Main Streamlit application entry point."""
    init_session_state()
    vector_store = get_vector_store()

    render_sidebar(vector_store)

    header_col, action_col = st.columns([5, 1])
    with header_col:
        st.markdown('<div class="app-title">Knowledge Assistant</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="app-subtitle">Ask questions. Get answers from your documents.</div>',
            unsafe_allow_html=True,
        )
    with action_col:
        st.write("")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Display existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources = msg.get("sources") or []
            if sources:
                sources_str = ", ".join(sources)
                st.markdown(
                    f'<div class="source-list"><strong>Sources:</strong> {sources_str}</div>',
                    unsafe_allow_html=True,
                )

    # Chat input
    user_query = st.chat_input("Ask a question about your documents...")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents and generating answer..."):
                    result = answer_question(user_query, vector_store=vector_store, top_k=4)

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)
                if sources:
                    sources_str = ", ".join(sources)
                    st.markdown(
                        f'<div class="source-list"><strong>Sources:</strong> {sources_str}</div>',
                        unsafe_allow_html=True,
                    )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )
            except (ValueError, RuntimeError) as err:
                st.error(str(err))
            except Exception as err:
                st.error(f"An unexpected error occurred: {err}")


if __name__ == "__main__":
    main()
