"""
Grounding DINO Garment Detector

Simple garment detection: Input image → Output garment types.
"""

import os
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from typing import List


class GroundingDINODetector:
    """Zero-shot garment detector using Grounding DINO."""

    _instance = None

    def __new__(cls):
        """Singleton pattern to ensure model loads only once."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize Grounding DINO model."""
        if self._initialized:
            return

        # Create cache directory
        os.makedirs("./models/grounding_dino", exist_ok=True)
        os.environ['TRANSFORMERS_CACHE'] = "./models/grounding_dino"

        try:
            print("🔄 Loading Grounding DINO model...")
            
            # Load model and processor
            model_id = "IDEA-Research/grounding-dino-base"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)

            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = self.model.to(self.device)
            self.model.eval()

            self._initialized = True
            print(f"✅ Grounding DINO loaded on {self.device}")

        except Exception as e:
            raise RuntimeError(f"Failed to load Grounding DINO: {e}")

    def detect_garments(self, image_path: str) -> List[str]:
        """
        Detect garment types in an image.

        Args:
            image_path: Path to image file

        Returns:
            List of detected garment type names (e.g., ['shirt', 'pants', 'shoes'])

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image processing fails
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Default fashion prompt
        text_prompt = self._get_fashion_prompt()

        try:
            # Load image
            image = Image.open(image_path).convert("RGB")
            
            # Prepare inputs
            inputs = self.processor(
                images=image, 
                text=text_prompt, 
                return_tensors="pt"
            ).to(self.device)

            # Run detection
            with torch.no_grad():
                outputs = self.model(**inputs)

            # Post-process results
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.25,
                text_threshold=0.20,
                target_sizes=[image.size[::-1]]
            )[0]

            # Extract unique garment labels (use text_labels for v4.51+)
            if "text_labels" in results:
                labels = results["text_labels"]
            elif "labels" in results:
                # Fallback: labels might be integer IDs, need to map from prompt
                labels = []
                prompt_items = text_prompt.split(" . ")
                label_ids = results["labels"]
                for label_id in label_ids:
                    if isinstance(label_id, int) and label_id < len(prompt_items):
                        labels.append(prompt_items[label_id].strip())
            else:
                labels = []
            
            # Get unique garment types
            garment_types = []
            seen = set()
            
            for label in labels:
                if isinstance(label, str):
                    # Clean label: lowercase, strip, remove extra spaces
                    label_clean = " ".join(label.lower().strip().split())
                    if label_clean and label_clean not in seen:
                        garment_types.append(label_clean)
                        seen.add(label_clean)

            return garment_types

        except Exception as e:
            raise ValueError(f"Failed to process image {image_path}: {e}")

    def _get_fashion_prompt(self) -> str:
        """Get fashion detection prompt."""
        items = [
            "shirt", "t-shirt", "top", "blouse", "sweater", "hoodie",
            "pants", "jeans", "trousers", "shorts", "skirt",
            "dress", "jumpsuit",
            "jacket", "coat", "blazer", "cardigan",
            "tie", "scarf", "belt", "hat", "cap", "glasses", "bag",
            "shoes", "boots", "sneakers"
        ]
        return " . ".join(items) + " ."


# Global instance
_detector = None

def detect_garments(image_path: str) -> List[str]:
    """
    Detect garment types in an image.

    Args:
        image_path: Path to image file

    Returns:
        List of detected garment type names

    Example:
        garments = detect_garments("image.jpg")
        # Returns: ['dress', 'shoes', 'hat']
    """
    global _detector
    if _detector is None:
        _detector = GroundingDINODetector()
    return _detector.detect_garments(image_path)