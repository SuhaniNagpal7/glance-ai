"""
Fashion-CLIP Image Embedder
"""

import os
import numpy as np
from PIL import Image
from fashion_clip import fashion_clip
import torch
from typing import List, Union


class FashionClipEmbedder:
    """Fashion-CLIP embedder with automatic caching."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # Create models directory (relative to project root)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        models_dir = os.path.join(project_root, "models")
        os.makedirs(models_dir, exist_ok=True)
        os.environ['TORCH_HOME'] = models_dir

        try:
            print("Loading Fashion-CLIP model...")
            self.model = fashion_clip.FashionCLIP('fashion-clip')
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Move to GPU if available
            if self.device == "cuda" and hasattr(self.model, 'to'):
                self.model = self.model.to(self.device)
            
            self._initialized = True
            print(f"Model loaded on {self.device}")
        except Exception as e:
            raise RuntimeError(f"Failed to load Fashion-CLIP model: {e}")

    def embed(self, image_path: str) -> np.ndarray:
        """Generate embedding for single image."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            image = Image.open(image_path).convert('RGB')
            with torch.no_grad():
                embedding = self.model.encode_images([image], batch_size=1)[0]
            embedding = np.array(embedding)
            return embedding / np.linalg.norm(embedding)
        except Exception as e:
            raise ValueError(f"Failed to process {image_path}: {e}")

    def embed_batch(self, image_paths: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for multiple images (MUCH FASTER).

        Args:
            image_paths: List of image file paths
            batch_size: Images to process simultaneously

        Returns:
            Array of shape (n_images, 512) - same order as input, with failed images as zero vectors
        """
        # Pre-allocate with zeros to maintain input-output correspondence
        embeddings = np.zeros((len(image_paths), 512))

        images = []
        valid_indices = []

        for idx, path in enumerate(image_paths):
            try:
                img = Image.open(path).convert('RGB')
                images.append(img)
                valid_indices.append(idx)
            except Exception as e:
                print(f"Warning: Skipping {path}: {e}")
                # embeddings[idx] remains zeros

        if not images:
            return embeddings  # Return zero embeddings if no valid images

        # Process valid images in batches
        all_embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            with torch.no_grad():
                batch_embs = self.model.encode_images(batch, batch_size=len(batch))
            all_embeddings.append(batch_embs)

        # Combine and normalize valid embeddings
        valid_embeddings = np.vstack(all_embeddings)
        norms = np.linalg.norm(valid_embeddings, axis=1, keepdims=True)
        valid_embeddings = valid_embeddings / norms

        # Place valid embeddings in correct positions
        for i, idx in enumerate(valid_indices):
            embeddings[idx] = valid_embeddings[i]

        return embeddings

    def get_text_embedding(self, text_query: str) -> np.ndarray:
        """
        Generate Fashion-CLIP embedding for text query.

        Args:
            text_query: Natural language text (e.g., "person wearing red shirt")

        Returns:
            Normalized 512-dimensional embedding vector
        """
        if not text_query or not isinstance(text_query, str):
            raise ValueError("text_query must be a non-empty string")

        try:
            with torch.no_grad():
                # Encode text using Fashion-CLIP
                text_features = self.model.encode_text([text_query], batch_size=1)[0]

            # Normalize
            text_embedding = np.array(text_features)
            text_embedding = text_embedding / np.linalg.norm(text_embedding)

            return text_embedding

        except Exception as e:
            raise ValueError(f"Failed to process text query '{text_query}': {e}")


# Global instance
_embedder = None

def get_embedding(image_path: Union[str, List[str]]) -> np.ndarray:
    """
    Get embeddings for one or more images.
    
    Args:
        image_path: Single path or list of paths
    
    Returns:
        Single embedding or batch of embeddings
    """
    global _embedder
    if _embedder is None:
        _embedder = FashionClipEmbedder()
    
    if isinstance(image_path, list):
        return _embedder.embed_batch(image_path)
    return _embedder.embed(image_path)


def get_text_embedding(text_query: str) -> np.ndarray:
    """
    Get Fashion-CLIP text embedding for a query.

    Args:
        text_query: Natural language text query

    Returns:
        Normalized 512-dimensional text embedding
    """
    global _embedder
    if _embedder is None:
        _embedder = FashionClipEmbedder()
    return _embedder.get_text_embedding(text_query)