"""
Fashion Retriever

Fast initial retrieval using unified embeddings and FAISS for candidate selection.
"""

import os
import json
import numpy as np
import faiss
from typing import List, Dict, Optional
from indexer.attributes import get_text_embedding, match_style_query, match_scene_query


class FashionRetriever:
    """FAISS-based retriever for fast candidate selection using fashion-only embeddings."""

    def __init__(self,
                 index_path: str = "data/processed/fashion.index",
                 unified_embeddings_path: str = "data/processed/unified_embeddings.npy",
                 metadata_path: str = "data/processed/metadata.json"):
        """
        Initialize retriever with FAISS index, embeddings, and metadata.

        Args:
            index_path: Path to fashion-only FAISS index file
            unified_embeddings_path: Path to unified embeddings for reranker access
            metadata_path: Path to metadata JSON file
        """
        self.index_path = index_path
        self.unified_embeddings_path = unified_embeddings_path
        self.metadata_path = metadata_path

        # Load components
        self.index = self._load_index()
        self.unified_embeddings = self._load_unified_embeddings()
        self.metadata = self._load_metadata()
        self.image_paths = list(self.metadata.keys())

        print(f"Loaded retriever with {len(self.image_paths)} indexed images")

    def _load_index(self) -> faiss.Index:
        """Load FAISS index from file."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}")

        index = faiss.read_index(self.index_path)
        print(f"Loaded FAISS index with {index.ntotal} vectors, dimension {index.d}")
        return index

    def _load_unified_embeddings(self) -> np.ndarray:
        """Load unified embeddings array from file (for reranker access)."""
        if not os.path.exists(self.unified_embeddings_path):
            raise FileNotFoundError(f"Unified embeddings not found at {self.unified_embeddings_path}")

        embeddings = np.load(self.unified_embeddings_path)
        print(f"Loaded unified embeddings: shape {embeddings.shape}, dtype {embeddings.dtype}")
        return embeddings

    def _load_metadata(self) -> Dict:
        """Load metadata dictionary from JSON file."""
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata not found at {self.metadata_path}")

        with open(self.metadata_path, 'r') as f:
            metadata = json.load(f)

        print(f"Loaded metadata for {len(metadata)} images")
        return metadata

    def search(self, query: str, top_k: int = 50) -> List[Dict]:
        """
        Search for similar images using unified query embedding.

        Args:
            query: Natural language query (e.g., "red dress in office")
            top_k: Number of candidate results to return

        Returns:
            List of dicts with image metadata and similarity scores
        """
        if not query or not isinstance(query, str):
            raise ValueError("Query must be a non-empty string")

        # Generate fashion-only query embedding (512-dim: Fashion-CLIP only)
        query_embedding = get_text_embedding(query)
        query_embedding = query_embedding.astype(np.float32)

        # Ensure embedding is properly shaped for FAISS
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Search FAISS index
        distances, indices = self.index.search(query_embedding, top_k)

        # Convert to similarity scores and format results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx == -1:  # FAISS returns -1 for invalid results
                continue

            # Convert L2 distance to cosine similarity (since embeddings are normalized)
            similarity = 1.0 / (1.0 + distance)  # Approximation for normalized vectors

            # Get image path from index
            image_key = self.image_paths[idx]

            results.append({
                'index': int(idx),
                'image_key': image_key,
                'image_path': self.metadata[image_key]['image_path'],
                'similarity': float(similarity),
                'metadata': self.metadata[image_key],
                'query': query
            })

        return results

    def search_by_embedding(self, query_embedding: np.ndarray, top_k: int = 100) -> List[Dict]:
        """
        Search for similar images using a pre-computed Fashion-CLIP embedding.

        Args:
            query_embedding: Fashion-CLIP embedding vector (512-dim) from uploaded image
            top_k: Number of candidate results to return

        Returns:
            List of dicts with image metadata and similarity scores
        """
        if query_embedding is None:
            raise ValueError("Query embedding cannot be None")

        # Ensure embedding is properly shaped and typed for FAISS
        query_embedding = query_embedding.astype(np.float32)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Normalize embedding (FAISS index uses normalized vectors)
        norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        if norm[0, 0] > 0:
            query_embedding = query_embedding / norm

        # Search FAISS index
        distances, indices = self.index.search(query_embedding, top_k)

        # Convert to similarity scores and format results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx == -1:  # FAISS returns -1 for invalid results
                continue

            # Convert L2 distance to cosine similarity (since embeddings are normalized)
            similarity = 1.0 / (1.0 + distance)  # Approximation for normalized vectors

            # Get image path from index
            image_key = self.image_paths[idx]

            results.append({
                'index': int(idx),
                'image_key': image_key,
                'image_path': self.metadata[image_key]['image_path'],
                'similarity': float(similarity),
                'metadata': self.metadata[image_key],
                'query': 'image_upload'
            })

        return results

    def get_image_count(self) -> int:
        """Get total number of indexed images."""
        return len(self.image_paths)

    def get_index_info(self) -> Dict:
        """Get information about the loaded index."""
        return {
            'total_images': len(self.image_paths),
            'embedding_dimension': self.index.d,
            'index_type': type(self.index).__name__,
            'unified_embeddings_shape': self.unified_embeddings.shape,
            'unified_embeddings_dtype': str(self.unified_embeddings.dtype)
        }


# Global instance for easy access
_retriever = None

def get_retriever() -> FashionRetriever:
    """Get global retriever instance (singleton pattern)."""
    global _retriever
    if _retriever is None:
        _retriever = FashionRetriever()
    return _retriever

def search_images(query: str, top_k: int = 50) -> List[Dict]:
    """
    Convenience function for quick image search.

    Args:
        query: Natural language query
        top_k: Number of results to return

    Returns:
        List of search results
    """
    retriever = get_retriever()
    return retriever.search(query, top_k=top_k)
