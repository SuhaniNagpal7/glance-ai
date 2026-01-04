"""
CLIP Style Embedding Service

Open-ended style embedding service using OpenAI CLIP.
Creates embeddings that can match any style description (vintage, formal, streetwear, etc.).
"""

import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel


class CLIPStyleEmbedder:
    """CLIP-based style embedder for open-ended style matching."""

    _instance = None

    def __new__(cls):
        """Singleton pattern to ensure model loads only once."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize CLIP model for style embeddings."""
        if self._initialized:
            return

        try:
            print("🔄 Loading CLIP style model...")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device == "cuda":
                self.model = self.model.to(self.device)

            self._initialized = True
            print(f"✅ CLIP style model loaded on {self.device}")

        except Exception as e:
            raise RuntimeError(f"Failed to load CLIP style model: {e}")

    def get_style_embedding(self, image_path: str) -> np.ndarray:
        """
        Extract style embedding from an image.

        Args:
            image_path: Path to image file

        Returns:
            Normalized 512-dimensional style embedding as numpy array

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image processing fails
        """
        if not image_path or not isinstance(image_path, str):
            raise ValueError("image_path must be a non-empty string")

        if not torch.cuda.is_available():
            torch.cuda.empty_cache()  # Clear cache on CPU

        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')

            # Process with CLIP
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)

            # Convert to numpy and normalize
            embedding = image_features.cpu().numpy().flatten()
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except FileNotFoundError:
            raise FileNotFoundError(f"Image not found: {image_path}")
        except Exception as e:
            raise ValueError(f"Failed to process image {image_path}: {e}")

    def match_style_query(self, text_query: str) -> np.ndarray:
        """
        Create embedding for style text query.

        Args:
            text_query: Style description (e.g., "casual weekend style", "bohemian aesthetic")

        Returns:
            Normalized 512-dimensional text embedding as numpy array

        Raises:
            ValueError: If query is empty or invalid
        """
        if not text_query or not isinstance(text_query, str):
            raise ValueError("text_query must be a non-empty string")

        if len(text_query.strip()) == 0:
            raise ValueError("text_query cannot be empty or whitespace only")

        try:
            # Process text with CLIP
            inputs = self.processor(text=[text_query], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)

            # Convert to numpy and normalize
            embedding = text_features.cpu().numpy().flatten()
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            raise ValueError(f"Failed to process text query '{text_query}': {e}")

    def compute_style_similarity(self, image_embedding: np.ndarray, text_embedding: np.ndarray) -> float:
        """
        Compute cosine similarity between image and text style embeddings.

        Args:
            image_embedding: Style embedding from image
            text_embedding: Style embedding from text query

        Returns:
            Cosine similarity score between -1 and 1
        """
        return np.dot(image_embedding, text_embedding)


# Global instance
_style_embedder = None

def get_style_embedding(image_path: str) -> np.ndarray:
    """
    Get CLIP style embedding for an image.

    Args:
        image_path: Path to image file

    Returns:
        Normalized 512-dimensional style embedding
    """
    global _style_embedder
    if _style_embedder is None:
        _style_embedder = CLIPStyleEmbedder()
    return _style_embedder.get_style_embedding(image_path)

def match_style_query(text_query: str) -> np.ndarray:
    """
    Get CLIP style embedding for a text query.

    Args:
        text_query: Style description

    Returns:
        Normalized 512-dimensional text embedding
    """
    global _style_embedder
    if _style_embedder is None:
        _style_embedder = CLIPStyleEmbedder()
    return _style_embedder.match_style_query(text_query)
