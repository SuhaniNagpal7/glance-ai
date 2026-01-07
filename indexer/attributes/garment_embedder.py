"""
Grounding DINO Garment Detector

Simple garment detection: Input image → Output garment types.
"""

import os
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, CLIPProcessor, CLIPModel
from typing import List, Dict, Tuple, Union


import threading

class GroundingDINODetector:
    """Zero-shot garment detector using Grounding DINO."""

    _instance = None
    _lock = threading.Lock()  # Thread-safe singleton

    def __new__(cls):
        """Thread-safe singleton pattern to ensure model loads only once."""
        if cls._instance is None:
            with cls._lock:
                # Double-check locking pattern
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize Grounding DINO model."""
        if self._initialized:
            return

        # Create cache directory (relative to project root)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        models_dir = os.path.join(project_root, "models", "grounding_dino")
        os.makedirs(models_dir, exist_ok=True)
        os.environ['TRANSFORMERS_CACHE'] = models_dir

        try:
            print("Loading Grounding DINO model...")
            
            # Load model and processor
            model_id = "IDEA-Research/grounding-dino-base"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)

            # Move to GPU if available (fix for meta tensor issue)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                self.model = self.model.to(self.device)
            except RuntimeError as e:
                if "meta tensor" in str(e).lower():
                    # Fallback: ensure model is fully loaded before moving
                    # This happens when model is loaded in parallel threads
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    # Try loading again
                    self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
                    self.model = self.model.to(self.device)
                else:
                    raise
            
            self.model.eval()
            
            # Use half precision (FP16) on GPU for 2x speedup with minimal accuracy loss
            if self.device == "cuda" and torch.cuda.is_available():
                try:
                    self.model = self.model.half()  # FP16
                    print("   Using FP16 (half precision) for faster inference")
                except Exception as e:
                    print(f"   Warning: Could not enable FP16: {e}")
            
            # Add lock for thread-safe inference
            self._inference_lock = threading.Lock()
            
            # Optimization: max image size for detection (speeds up significantly)
            self.max_detection_size = 800  # Resize to max 800px on longest side

            self._initialized = True
            print(f"Grounding DINO loaded on {self.device}")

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
            original_size = image.size  # Save for post-processing
            
            # OPTIMIZATION: Resize image for faster detection (minimal accuracy loss)
            # Resize to max 800px on longest side - speeds up 2-4x
            if max(image.size) > self.max_detection_size:
                ratio = self.max_detection_size / max(image.size)
                new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Prepare inputs
            inputs = self.processor(
                images=image, 
                text=text_prompt, 
                return_tensors="pt"
            ).to(self.device)
            
            # Convert to half precision if model is FP16
            if hasattr(self.model, 'dtype') and self.model.dtype == torch.float16:
                inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

            # Run detection (thread-safe)
            with self._inference_lock, torch.no_grad():
                outputs = self.model(**inputs)

            # Post-process results (use original size for accurate box coordinates)
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.25,
                text_threshold=0.20,
                target_sizes=[original_size[::-1]]  # Use original size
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

    def detect_and_save_garment_crops(
        self, 
        image_path: str, 
        output_dir: str = None
    ) -> List[Dict]:
        """
        Detect garments and save cropped images of each detected garment.

        Args:
            image_path: Path to input image
            output_dir: Directory to save cropped garment images (default: "garment_crops")

        Returns:
            List of dictionaries with garment info:
            [
                {
                    'garment': 'dress',
                    'crop_path': 'garment_crops/image_dress_0.jpg',
                    'confidence': 0.92
                },
                ...
            ]

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image processing fails
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Set default output directory relative to project root
        if output_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            output_dir = os.path.join(project_root, "garment_crops")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Default fashion prompt
        text_prompt = self._get_fashion_prompt()

        try:
            # Load image
            image = Image.open(image_path).convert("RGB")
            original_size = image.size  # Save for post-processing and cropping
            
            # OPTIMIZATION: Resize image for faster detection (minimal accuracy loss)
            # Resize to max 800px on longest side - speeds up 2-4x
            detection_image = image
            if max(image.size) > self.max_detection_size:
                ratio = self.max_detection_size / max(image.size)
                new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
                detection_image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Prepare inputs
            inputs = self.processor(
                images=detection_image, 
                text=text_prompt, 
                return_tensors="pt"
            ).to(self.device)
            
            # Convert to half precision if model is FP16
            if hasattr(self.model, 'dtype') and self.model.dtype == torch.float16:
                inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

            # Run detection (thread-safe)
            with self._inference_lock, torch.no_grad():
                outputs = self.model(**inputs)

            # Post-process results (use original size for accurate box coordinates)
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.25,
                text_threshold=0.20,
                target_sizes=[original_size[::-1]]  # Use original size
            )[0]

            # Extract boxes, scores, and labels
            boxes = results["boxes"].cpu().numpy()
            scores = results["scores"].cpu().numpy()
            
            # Get labels
            if "text_labels" in results:
                labels = results["text_labels"]
            elif "labels" in results:
                labels = []
                prompt_items = text_prompt.split(" . ")
                label_ids = results["labels"]
                for label_id in label_ids:
                    if isinstance(label_id, int) and label_id < len(prompt_items):
                        labels.append(prompt_items[label_id].strip())
            else:
                labels = []

            # Get base filename without extension
            base_name = os.path.splitext(os.path.basename(image_path))[0]

            # Process each detection
            saved_crops = []
            garment_counts = {}  # Track counts for same garment type

            for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
                if not isinstance(label, str):
                    continue

                # Clean label
                garment_name = " ".join(label.lower().strip().split())
                if not garment_name:
                    continue

                # Get bounding box coordinates
                x1, y1, x2, y2 = [int(coord) for coord in box]
                
                # Add padding
                padding = 5
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(image.width, x2 + padding)
                y2 = min(image.height, y2 + padding)

                # Crop garment
                crop = image.crop((x1, y1, x2, y2))

                # Generate filename
                if garment_name not in garment_counts:
                    garment_counts[garment_name] = 0
                else:
                    garment_counts[garment_name] += 1

                count = garment_counts[garment_name]
                safe_garment_name = garment_name.replace(" ", "_").replace("-", "_")
                crop_filename = f"{base_name}_{safe_garment_name}_{count}.jpg"
                crop_path = os.path.join(output_dir, crop_filename)

                # Save crop
                crop.save(crop_path, "JPEG", quality=95)

                saved_crops.append({
                    'garment': garment_name,
                    'crop_path': crop_path,
                    'confidence': float(score)
                })

            return saved_crops

        except Exception as e:
            raise ValueError(f"Failed to process image {image_path}: {e}")

    def detect_garments_with_colors(
        self,
        image_path: str,
        output_dir: str = None,
        n_colors: int = 3
    ) -> List[Dict]:
        """
        Detect garments, crop them, and detect colors - all in one step.

        Args:
            image_path: Path to input image
            output_dir: Directory to save cropped garment images (default: "garment_crops")
            n_colors: Number of dominant colors to detect per garment (default: 3)

        Returns:
            List of dictionaries with garment and color info:
            [
                {
                    'garment': 'dress',
                    'confidence': 0.92,
                    'primary_color': 'black',
                    'primary_rgb': [41, 46, 49],
                    'colors': [
                        {'name': 'black', 'rgb': [41, 46, 49], 'percentage': 38.6},
                        ...
                    ]
                },
                ...
            ]
            Note: Cropped images are automatically deleted after color detection.

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image processing fails
        """
        # Import color detector here to avoid circular imports
        from .color_detector import detect_color

        # First, detect and save garment crops
        saved_crops = self.detect_and_save_garment_crops(image_path, output_dir)

        # Then detect colors for each crop and delete the crop file after detection
        results = []
        for crop_info in saved_crops:
            crop_path = crop_info['crop_path']
            try:
                # Detect colors in the cropped image
                color_info = detect_color(crop_path, n_colors)
                
                # Combine garment and color information
                combined_result = {
                    'garment': crop_info['garment'],
                    'confidence': crop_info['confidence'],
                    'primary_color': color_info['primary_color'],
                    'primary_rgb': color_info['primary_rgb'],
                    'colors': color_info['colors']
                }
                results.append(combined_result)
                
                # Delete the cropped image after color detection
                try:
                    if os.path.exists(crop_path):
                        os.remove(crop_path)
                except Exception as e:
                    print(f"Warning: Failed to delete {crop_path}: {e}")
                    
            except Exception as e:
                # If color detection fails, still include garment info
                print(f"Warning: Color detection failed for {crop_path}: {e}")
                results.append({
                    'garment': crop_info['garment'],
                    'confidence': crop_info['confidence'],
                    'primary_color': 'unknown',
                    'primary_rgb': [0, 0, 0],
                    'colors': []
                })
                # Still try to delete the crop file even if color detection failed
                try:
                    if os.path.exists(crop_path):
                        os.remove(crop_path)
                except Exception:
                    pass

        return results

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

    def get_garment_embedding(self, garment_name: str) -> np.ndarray:
        """
        Get CLIP embedding for a garment description.
        Enables semantic matching (e.g., "shirt" matches "t-shirt", "blouse", "top").

        Args:
            garment_name: Garment description (e.g., "red shirt", "blue jeans", "dress")

        Returns:
            Normalized 512-dimensional embedding as numpy array

        Raises:
            ValueError: If garment_name is empty or invalid
        """
        if not garment_name or not isinstance(garment_name, str):
            raise ValueError("garment_name must be a non-empty string")
        
        if len(garment_name.strip()) == 0:
            raise ValueError("garment_name cannot be empty or whitespace only")

        # Load CLIP model for embeddings (lazy load)
        if not hasattr(self, '_clip_model'):
            try:
                print("Loading CLIP model for garment embeddings...")
                self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_device = "cuda" if torch.cuda.is_available() else "cpu"
                if self._clip_device == "cuda":
                    self._clip_model = self._clip_model.to(self._clip_device)
                self._clip_model.eval()
                print(f"CLIP model loaded on {self._clip_device}")
            except Exception as e:
                raise RuntimeError(f"Failed to load CLIP model for garment embeddings: {e}")

        try:
            # Create prompt for garment
            prompt = f"a photo of a {garment_name}"
            
            # Process text with CLIP
            inputs = self._clip_processor(text=[prompt], return_tensors="pt", padding=True)
            inputs = {k: v.to(self._clip_device) for k, v in inputs.items()}

            # CLIP inference doesn't need lock (separate model)
            with torch.no_grad():
                text_features = self._clip_model.get_text_features(**inputs)

            # Convert to numpy and normalize
            embedding = text_features.cpu().numpy().flatten()
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            raise ValueError(f"Failed to create garment embedding for '{garment_name}': {e}")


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
def detect_and_save_garment_crops(image_path: str, output_dir: str = None) -> List[Dict]:
    """
    Detect garments and save cropped images of each detected garment.

    Args:
        image_path: Path to input image
        output_dir: Directory to save cropped garment images (default: "garment_crops")

    Returns:
        List of dictionaries with garment info:
        [
            {
                'garment': 'dress',
                'crop_path': 'garment_crops/image_dress_0.jpg',
                'confidence': 0.92
            },
            ...
        ]

    Example:
        crops = detect_and_save_garment_crops("image.jpg")
        # Saves cropped images and returns info about saved crops
    """
    global _detector
    if _detector is None:
        _detector = GroundingDINODetector()
    return _detector.detect_and_save_garment_crops(image_path, output_dir)


def get_garment_embedding(garment_name: str) -> np.ndarray:
    """
    Get CLIP embedding for a garment description.
    Enables semantic matching for garment queries.

    Args:
        garment_name: Garment description (e.g., "red shirt", "blue jeans", or just "shirt")

    Returns:
        Normalized 512-dimensional embedding

    Example:
        emb = get_garment_embedding("red shirt")
        # Can match against "crimson top", "scarlet blouse", etc.
        
        emb = get_garment_embedding("shirt")
        # Can match against "t-shirt", "blouse", "top", etc.
    """
    global _detector
    if _detector is None:
        _detector = GroundingDINODetector()
    return _detector.get_garment_embedding(garment_name)


def get_garment_embeddings(garment_names: List[str]) -> np.ndarray:
    """
    Get CLIP embeddings for multiple garment names (without color info).
    Useful when you only have garment types from detection.

    Args:
        garment_names: List of garment type names (e.g., ['dress', 'shoes', 'hat'])

    Returns:
        Array of shape (n_garments, 512) with normalized embeddings

    Example:
        garments = detect_garments("image.jpg")  # Returns: ['dress', 'shoes']
        embeddings = get_garment_embeddings(garments)  # Returns: (2, 512) array
    """
    global _detector
    if _detector is None:
        _detector = GroundingDINODetector()
    
    if not garment_names:
        return np.array([]).reshape(0, 512)
    
    embeddings = []
    for garment_name in garment_names:
        emb = _detector.get_garment_embedding(garment_name)
        embeddings.append(emb)
    
    return np.array(embeddings)


def detect_garments_with_colors(
    image_path: str,
    output_dir: str = None,
    n_colors: int = 3
) -> List[Dict]:
    """
    Detect garments, crop them, and detect colors - all in one step.

    Args:
        image_path: Path to input image
        output_dir: Directory to save cropped garment images (default: "garment_crops")
        n_colors: Number of dominant colors to detect per garment (default: 3)

    Returns:
        List of dictionaries with garment and color info:
        [
            {
                'garment': 'dress',
                'confidence': 0.92,
                'primary_color': 'black',
                'primary_rgb': [41, 46, 49],
                'colors': [
                    {'name': 'black', 'rgb': [41, 46, 49], 'percentage': 38.6},
                    {'name': 'gray', 'rgb': [120, 120, 120], 'percentage': 34.4},
                    ...
                ]
            },
            ...
        ]
        Note: Cropped images are automatically deleted after color detection.

    Example:
        results = detect_garments_with_colors("image.jpg")
        # Returns combined garment and color information
        for item in results:
            print(f"{item['garment']}: {item['primary_color']}")
    """
    global _detector
    if _detector is None:
        _detector = GroundingDINODetector()
    return _detector.detect_garments_with_colors(image_path, output_dir, n_colors)
