#!/usr/bin/env python3
"""
Inspect Embedding Script

Usage: python inspect_embedding.py <image_path>

This script loads an image and shows its Fashion-CLIP embedding details.
"""

import sys
import numpy as np
from clip_embedder import FashionClipEmbedder


def main():
    if len(sys.argv) != 2:
        print("Usage: python inspect_embedding.py <image_path>")
        print("Example: python inspect_embedding.py image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        # Load embedder and get embedding
        embedder = FashionClipEmbedder()
        embedding = embedder.get_image_embedding(image_path)

        # Print embedding details
        print(f"📊 Embedding Analysis for: {image_path}")
        print(f"Shape: {embedding.shape}")
        print(f"Type: {type(embedding).__name__}")
        print(f"First 10 values: [{', '.join([f'{x:.4f}' for x in embedding[:10]])}]")
        print(f"Is normalized: {abs(np.linalg.norm(embedding) - 1.0) < 1e-6}")
        print(f"Value range: [{embedding.min():.4f}, {embedding.max():.4f}]")
        print(f"L2 norm: {np.linalg.norm(embedding):.6f}")

    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
