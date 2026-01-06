"""
Attribute Extraction Services

Standalone services for extracting fashion attributes:
- clip_embedder: Fashion-CLIP embeddings
- color_detector: Color detection using ResNet
- garment_embedder: Garment detection using Grounding DINO
- scene_classifier: Scene classification using CLIP
- style_embedder: Style embeddings using CLIP
"""

from .clip_embedder import get_embedding, get_text_embedding, FashionClipEmbedder
from .color_detector import detect_color, get_color_embedding, get_color_embeddings, ColorDetector
from .garment_embedder import (
    detect_garments,
    detect_and_save_garment_crops,
    detect_garments_with_colors,
    get_garment_embedding,
    get_garment_embeddings,
    GroundingDINODetector
)
from .scene_classifier import (
    get_scene_embedding,
    match_scene_query,
    CLIPSceneEmbedder
)
from .style_embedder import (
    get_style_embedding,
    match_style_query,
    CLIPStyleEmbedder
)

__all__ = [
    # CLIP Embedder
    'get_embedding',
    'get_text_embedding',
    'FashionClipEmbedder',
    # Color Detector
    'detect_color',
    'get_color_embedding',
    'get_color_embeddings',
    'ColorDetector',
    # Garment Embedder
    'detect_garments',
    'detect_and_save_garment_crops',
    'detect_garments_with_colors',
    'get_garment_embedding',
    'get_garment_embeddings',
    'GroundingDINODetector',
    # Scene Classifier
    'get_scene_embedding',
    'match_scene_query',
    'CLIPSceneEmbedder',
    # Style Embedder
    'get_style_embedding',
    'match_style_query',
    'CLIPStyleEmbedder',
]
