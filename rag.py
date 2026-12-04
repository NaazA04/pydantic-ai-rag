"""Retrieval-Augmented Generation (RAG) pipeline separating retrieval and generation."""

from typing import Any

from pydantic_ai import Agent

from agent import create_rag_agent
from vector_store import VectorStore


def retrieve_context(
    query: str,
    vector_store: VectorStore,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Step 1: Retrieve the most relevant document chunks from ChromaDB."""
    return vector_store.search(query=query, top_k=top_k)


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a readable context block for the LLM."""
    formatted_parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "Unknown")
        text = chunk.get("text", "").strip()
        formatted_parts.append(f"[Excerpt {idx} | Source: {source}]\n{text}")
    return "\n\n".join(formatted_parts)


def extract_source_names(chunks: list[dict[str, Any]]) -> list[str]:
    """Return unique source document names in order of appearance."""
    seen: set[str] = set()
    sources: list[str] = []
    for chunk in chunks:
        source = chunk.get("source")
        if source and source not in seen:
            seen.add(source)
            sources.append(source)
    return sources


def generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
    agent: Agent[None, str] | None = None,
) -> str:
    """Step 2: Generate an answer using the Pydantic AI agent and retrieved context."""
    rag_agent = agent or create_rag_agent()
    context_text = format_context(chunks)

    prompt = (
        "Answer the user's question using only the document excerpts below.\n\n"
        f"Document Context:\n{context_text}\n\n"
        f"User Question: {query}"
    )

    result = rag_agent.run_sync(prompt)
    return result.output.strip()


def answer_question(
    query: str,
    vector_store: VectorStore,
    top_k: int = 4,
    agent: Agent[None, str] | None = None,
) -> dict[str, Any]:
    """Run the end-to-end RAG workflow for a user question.

    Args:
        query: User's question.
        vector_store: Initialized VectorStore instance.
        top_k: Number of relevant chunks to retrieve (default 4).
        agent: Optional pre-configured Pydantic AI agent.

    Returns:
        Dictionary with 'answer' (str), 'sources' (list[str]), and 'chunks' (list[dict]).

    Raises:
        ValueError: If the query is empty or configuration (e.g. API key) is invalid.
        RuntimeError: If retrieval or LLM generation fails.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Please enter a non-empty question.")

    try:
        chunks = retrieve_context(cleaned_query, vector_store=vector_store, top_k=top_k)
    except Exception as exc:
        raise RuntimeError(f"Failed to retrieve documents: {exc}") from exc

    if not chunks:
        return {
            "answer": (
                "Your knowledge base is currently empty. "
                "Please upload at least one PDF or TXT document in the sidebar first."
            ),
            "sources": [],
            "chunks": [],
        }

    sources = extract_source_names(chunks)

    try:
        answer = generate_answer(cleaned_query, chunks=chunks, agent=agent)
    except ValueError:
        # Re-raise configuration errors (such as missing GROQ_API_KEY) directly
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to generate answer with Groq: {exc}") from exc

    return {
        "answer": answer,
        "sources": sources,
        "chunks": chunks,
    }
