"""
Fashion-CLIP Image Embedder Service

This module provides functionality to generate embeddings for images using
Fashion-CLIP, a CLIP model fine-tuned on fashion data.
"""

import numpy as np
from PIL import Image
from fashion_clip import fashion_clip
import torch


class FashionClipEmbedder:
    """Fashion-CLIP embedder for generating image embeddings."""

    def __init__(self):
        """Initialize the Fashion-CLIP model."""
        try:
            self.model = fashion_clip.FashionCLIP('fashion-clip')
            print("Fashion-CLIP model loaded successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to load Fashion-CLIP model: {e}")

    def get_image_embedding(self, image_path: str) -> np.ndarray:
        """
        Generate normalized embedding vector for an image.

        Args:
            image_path: Path to the image file

        Returns:
            Normalized 512-dimensional embedding vector as numpy array

        Raises:
            FileNotFoundError: If image file doesn't exist
            ValueError: If image cannot be processed
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')

            # Generate embedding using Fashion-CLIP
            with torch.no_grad():
                embedding = self.model.encode_images([image], batch_size=1)[0]

            # Normalize the embedding
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except FileNotFoundError:
            raise FileNotFoundError(f"Image file not found: {image_path}")
        except Exception as e:
            raise ValueError(f"Failed to process image {image_path}: {e}")
