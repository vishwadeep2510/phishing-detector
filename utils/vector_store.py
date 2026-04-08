# utils/vector_store.py
# Implements Section III-B: Vector Space Construction
# Uses FAISS IndexFlatIP (inner product = cosine sim on L2-normalized vectors)

import os
import pickle
import numpy as np
import faiss
from utils.embedder import embed_email, embed_batch


class VectorStore:
    """
    FAISS-backed vector store for email embeddings.
    Stores embeddings + original email dicts for retrieval.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        # IndexFlatIP = exact inner product search
        # On L2-normalized vectors, inner product == cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        self.emails = []   # parallel list: emails[i] matches index vector i
        print(f"VectorStore initialized (dim={dimension})")

    def add_emails(self, emails: list[dict]) -> None:
        """
        Add a list of preprocessed email dicts to the index.
        Embeds them in batch then adds to FAISS.
        """
        if not emails:
            return
        print(f"  Embedding {len(emails)} emails...")
        vectors = embed_batch(emails, show_progress=True)
        self.index.add(vectors)
        self.emails.extend(emails)
        print(f"  Index now contains {self.index.ntotal} vectors.")

    def retrieve(self, query_email: dict, k: int = 5) -> list[dict]:
        """
        Retrieve top-k most similar emails to a query.
        This is Algorithm 2 from the paper.

        Args:
            query_email: preprocessed email dict
            k: number of similar emails to retrieve (paper uses k=5)

        Returns:
            List of k most similar email dicts
        """
        if self.index.ntotal == 0:
            return []

        # Embed and normalize query
        query_vec = embed_email(query_email).reshape(1, -1)

        # FAISS kNN search — returns distances and indices
        actual_k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_vec, actual_k)

        # Return the actual email dicts (not just indices)
        results = []
        for idx in indices[0]:
            if idx >= 0:  # FAISS returns -1 for empty slots
                results.append(self.emails[idx])
        return results

    def save(self, path: str) -> None:
        """Save index and emails to disk for reuse."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        faiss.write_index(self.index, path + ".faiss")
        with open(path + ".pkl", "wb") as f:
            pickle.dump(self.emails, f)
        print(f"VectorStore saved to {path}")

    def load(self, path: str) -> None:
        """Load index and emails from disk."""
        self.index = faiss.read_index(path + ".faiss")
        with open(path + ".pkl", "rb") as f:
            self.emails = pickle.load(f)
        print(f"VectorStore loaded. {self.index.ntotal} vectors.")

    def __len__(self):
        return self.index.ntotal