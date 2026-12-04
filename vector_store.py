"""ChromaDB vector store and Sentence Transformers embedding operations."""

from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "knowledge_base"
DEFAULT_PERSIST_DIR = "./chroma_db"


class VectorStore:
    """Manages document embeddings and semantic search using ChromaDB."""

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
    ) -> None:
        self.persist_directory = str(persist_directory)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.device = device

        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        # Explicitly use CPU to avoid Apple Silicon PyTorch MPS backend crashes
        # (NSInvalidArgumentException on MPSNDArray arrayViewWithShape:strides:).
        self.embedder = SentenceTransformer(
            self.embedding_model_name,
            device=self.device,
        )

    def add_document(self, filename: str, chunks: list[str]) -> int:
        """Embed and store text chunks for a document in ChromaDB.

        If a document with the same filename already exists, its previous
        chunks are replaced so re-uploading keeps the knowledge base clean.

        Args:
            filename: Name of the source document.
            chunks: Non-empty list of text chunks extracted from the document.

        Returns:
            Number of chunks stored.

        Raises:
            ValueError: If filename or chunks are empty.
        """
        if not filename.strip():
            raise ValueError("Filename cannot be empty.")
        if not chunks:
            raise ValueError(f"No text chunks to store for '{filename}'.")

        # Remove old chunks for the same filename if it was uploaded before
        self.collection.delete(where={"source": filename})

        embeddings = self.embedder.encode(chunks, show_progress_bar=False).tolist()
        ids = [f"{filename}::chunk_{idx}" for idx in range(len(chunks))]
        metadatas = [
            {"source": filename, "chunk_index": idx} for idx in range(len(chunks))
        ]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Retrieve the top-k most semantically similar chunks for a query.

        Args:
            query: User question or search query.
            top_k: Maximum number of chunks to return (typically 3 to 5).

        Returns:
            List of dicts containing 'text', 'source', 'chunk_index', and 'distance'.
        """
        if not query.strip():
            return []

        total_chunks = self.collection.count()
        if total_chunks == 0:
            return []

        n_results = min(top_k, total_chunks)
        query_embedding = self.embedder.encode([query], show_progress_bar=False).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: list[dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            retrieved.append(
                {
                    "text": doc,
                    "source": meta.get("source", "Unknown"),
                    "chunk_index": meta.get("chunk_index", 0),
                    "distance": float(dist),
                }
            )
        return retrieved

    def list_documents(self) -> dict[str, int]:
        """Return a mapping of stored document filenames to their chunk counts."""
        if self.collection.count() == 0:
            return {}

        data = self.collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in data.get("metadatas", []):
            source = meta.get("source", "Unknown")
            counts[source] = counts.get(source, 0) + 1

        return dict(sorted(counts.items()))

    def delete_document(self, filename: str) -> None:
        """Delete all chunks belonging to a specific document."""
        self.collection.delete(where={"source": filename})

    def clear(self) -> None:
        """Remove all documents and chunks from the knowledge base."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
