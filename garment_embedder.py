"""
CLIP Garment Embedding Service

Garment detection and embedding service using OpenAI CLIP.
Detects garments in images and creates embeddings for any garment description.
"""

import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from typing import Dict, List


class CLIPGarmentEmbedder:
    """CLIP-based garment detector and embedder."""

    # Predefined garment categories for detection
    GARMENT_PROMPTS = [
        'shirt', 'pants', 'jacket', 'tie', 'dress', 'hoodie', 'sweater',
        'coat', 'skirt', 'blazer', 'jeans', 't-shirt', 'shoes', 'hat',
        'scarf', 'belt', 'shorts', 'suit'
    ]

    _instance = None

    def __new__(cls):
        """Singleton pattern to ensure model loads only once."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize CLIP model for garment analysis."""
        if self._initialized:
            return

        try:
            print("🔄 Loading CLIP garment model...")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device == "cuda":
                self.model = self.model.to(self.device)

            self._initialized = True
            print(f"✅ CLIP garment model loaded on {self.device}")

        except Exception as e:
            raise RuntimeError(f"Failed to load CLIP garment model: {e}")

    def get_garment_embeddings(self, image_path: str, threshold: float = 0.25) -> Dict[str, np.ndarray]:
        """
        Detect garments in image and create embeddings for each detected garment.

        Args:
            image_path: Path to image file
            threshold: Similarity threshold for garment detection (default: 0.25)

        Returns:
            Dictionary mapping detected garment names to their embeddings
            Example: {'shirt': array([...]), 'tie': array([...])}

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image processing fails
        """
        if not image_path or not isinstance(image_path, str):
            raise ValueError("image_path must be a non-empty string")

        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_input = self.processor(images=image, return_tensors="pt")
            image_input = {k: v.to(self.device) for k, v in image_input.items()}

            # Get image embedding
            with torch.no_grad():
                image_features = self.model.get_image_features(**image_input)
                image_embedding = image_features.cpu().numpy().flatten()
                image_embedding = image_embedding / np.linalg.norm(image_embedding)

            # Check each garment against the image
            detected_garments = {}

            for garment in self.GARMENT_PROMPTS:
                # Create prompt: "a {garment} in this outfit"
                prompt = f"a {garment} in this outfit"
                text_input = self.processor(text=[prompt], return_tensors="pt", padding=True)
                text_input = {k: v.to(self.device) for k, v in text_input.items()}

                # Get text embedding
                with torch.no_grad():
                    text_features = self.model.get_text_features(**text_input)
                    text_embedding = text_features.cpu().numpy().flatten()
                    text_embedding = text_embedding / np.linalg.norm(text_embedding)

                # Calculate similarity
                similarity = np.dot(image_embedding, text_embedding)

                # If similarity above threshold, include this garment
                if similarity > threshold:
                    detected_garments[garment] = text_embedding

            return detected_garments

        except FileNotFoundError:
            raise FileNotFoundError(f"Image not found: {image_path}")
        except Exception as e:
            raise ValueError(f"Failed to process image {image_path}: {e}")

    def match_garment_query(self, garment_description: str) -> np.ndarray:
        """
        Create embedding for any garment description.

        Args:
            garment_description: Any garment description (e.g., "leather jacket", "striped shirt")

        Returns:
            Normalized 512-dimensional embedding for the garment description

        Raises:
            ValueError: If description is empty or invalid
        """
        if not garment_description or not isinstance(garment_description, str):
            raise ValueError("garment_description must be a non-empty string")

        if len(garment_description.strip()) == 0:
            raise ValueError("garment_description cannot be empty or whitespace only")

        try:
            # Create prompt: "a {description} in this outfit"
            prompt = f"a {garment_description} in this outfit"
            text_input = self.processor(text=[prompt], return_tensors="pt", padding=True)
            text_input = {k: v.to(self.device) for k, v in text_input.items()}

            with torch.no_grad():
                text_features = self.model.get_text_features(**text_input)
                embedding = text_features.cpu().numpy().flatten()
                embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            raise ValueError(f"Failed to process garment description '{garment_description}': {e}")

    def find_best_garment_match(self, image_path: str, garment_description: str) -> Dict[str, float]:
        """
        Find the best matching garment in the image for a given description.

        Args:
            image_path: Path to image file
            garment_description: Garment description to match

        Returns:
            Dictionary with 'best_match' garment name and 'similarity' score
        """
        # Get detected garments
        detected_garments = self.get_garment_embeddings(image_path)

        if not detected_garments:
            return {'best_match': None, 'similarity': 0.0}

        # Get query embedding
        query_embedding = self.match_garment_query(garment_description)

        # Find best match
        best_garment = None
        best_similarity = -1.0

        for garment_name, garment_embedding in detected_garments.items():
            similarity = np.dot(query_embedding, garment_embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_garment = garment_name

        return {
            'best_match': best_garment,
            'similarity': best_similarity,
            'detected_garments': list(detected_garments.keys())
        }


# Global instance
_garment_embedder = None

def get_garment_embeddings(image_path: str, threshold: float = 0.25) -> Dict[str, np.ndarray]:
    """
    Get garment embeddings for detected garments in an image.

    Args:
        image_path: Path to image file
        threshold: Detection threshold (default: 0.25)

    Returns:
        Dictionary mapping garment names to embeddings
    """
    global _garment_embedder
    if _garment_embedder is None:
        _garment_embedder = CLIPGarmentEmbedder()
    return _garment_embedder.get_garment_embeddings(image_path, threshold)

def match_garment_query(garment_description: str) -> np.ndarray:
    """
    Get embedding for any garment description.

    Args:
        garment_description: Garment description

    Returns:
        Normalized embedding for the description
    """
    global _garment_embedder
    if _garment_embedder is None:
        _garment_embedder = CLIPGarmentEmbedder()
    return _garment_embedder.match_garment_query(garment_description)
