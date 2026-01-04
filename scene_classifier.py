"""
CLIP Scene Embedding Service

Open-ended scene embedding using OpenAI CLIP.
Can match against ANY scene description without predefined categories.
"""

import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from typing import Dict


class CLIPSceneEmbedder:
    """CLIP-based open-ended scene embedder."""

    _instance = None

    def __new__(cls):
        """Singleton pattern to ensure model loads only once."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize CLIP model for scene embedding."""
        if self._initialized:
            return

        try:
            print("🔄 Loading CLIP scene embedding model...")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device == "cuda":
                self.model = self.model.to(self.device)
            
            self.model.eval()

            self._initialized = True
            print(f"✅ CLIP scene embedder loaded on {self.device}")

        except Exception as e:
            raise RuntimeError(f"Failed to load CLIP scene model: {e}")

    def get_scene_embedding(self, image_path: str) -> np.ndarray:
        """
        Get scene/location embedding from image.
        
        This embedding can match against ANY scene description:
        - "modern office"
        - "park bench"  
        - "city street"
        - "beach"
        - "coffee shop"
        - "wedding venue"
        etc.

        Args:
            image_path: Path to image file

        Returns:
            Normalized 512-dimensional scene embedding

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image processing fails
        """
        if not image_path or not isinstance(image_path, str):
            raise ValueError("image_path must be a non-empty string")

        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')

            # Get image features
            image_input = self.processor(images=image, return_tensors="pt")
            image_input = {k: v.to(self.device) for k, v in image_input.items()}

            with torch.no_grad():
                image_features = self.model.get_image_features(**image_input)
                embedding = image_features.cpu().numpy().flatten()
                # Normalize
                embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except FileNotFoundError:
            raise FileNotFoundError(f"Image not found: {image_path}")
        except Exception as e:
            raise ValueError(f"Failed to get scene embedding for {image_path}: {e}")

    def match_scene_query(self, scene_description: str) -> np.ndarray:
        """
        Create embedding for any scene/location description.

        Args:
            scene_description: Any scene description
                Examples:
                - "inside a modern office"
                - "sitting on a park bench"
                - "on a city street"
                - "at the beach"
                - "in a coffee shop"

        Returns:
            Normalized 512-dimensional embedding for the scene description

        Raises:
            ValueError: If description is empty or invalid
        """
        if not scene_description or not isinstance(scene_description, str):
            raise ValueError("scene_description must be a non-empty string")
        
        if len(scene_description.strip()) == 0:
            raise ValueError("scene_description cannot be empty or whitespace only")

        try:
            # Create location-focused prompt
            prompt = f"a photo taken {scene_description}"

            text_inputs = self.processor(
                text=[prompt],
                return_tensors="pt",
                padding=True
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}

            with torch.no_grad():
                text_features = self.model.get_text_features(**text_inputs)
                embedding = text_features.cpu().numpy().flatten()
                # Normalize
                embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            raise ValueError(f"Failed to process scene description '{scene_description}': {e}")


# Global instance
_scene_embedder = None

def get_scene_embedding(image_path: str) -> np.ndarray:
    """
    Get scene embedding from an image.
    Can match against any scene description.

    Args:
        image_path: Path to image file

    Returns:
        Normalized scene embedding
    """
    global _scene_embedder
    if _scene_embedder is None:
        _scene_embedder = CLIPSceneEmbedder()
    return _scene_embedder.get_scene_embedding(image_path)

def match_scene_query(scene_description: str) -> np.ndarray:
    """
    Get embedding for any scene description.

    Args:
        scene_description: Scene description

    Returns:
        Normalized embedding for the description
    """
    global _scene_embedder
    if _scene_embedder is None:
        _scene_embedder = CLIPSceneEmbedder()
    return _scene_embedder.match_scene_query(scene_description)
