"""
Vector Store Builder

Builds FAISS vector indices from saved embeddings for efficient similarity search.
This script runs AFTER the main indexer has created the embedding files.
"""

import os
import argparse
import numpy as np
import faiss
from typing import Tuple


class VectorStoreBuilder:
    """
    Builds FAISS vector indices from numpy embeddings.
    
    Converts pre-computed embeddings into efficient FAISS indices
    for fast similarity search during retrieval.
    """
    
    def __init__(self, data_dir: str = "data/processed"):
        """
        Initialize Vector Store Builder.
        
        Args:
            data_dir: Directory containing saved embeddings (.npy files)
        """
        self.data_dir = data_dir
        
        # Verify data directory exists
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        print(f"🔧 Vector Store Builder initialized")
        print(f"📁 Data directory: {data_dir}")
    
    def _load_embeddings(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load embedding arrays from disk (supports both unified and separate formats).
        
        Returns:
            Tuple of (fashionclip_embeddings, style_embeddings, scene_embeddings)
        """
        print(f"\n📥 Loading embeddings...")
        
        # Try unified format first (preferred)
        unified_path = os.path.join(self.data_dir, "unified_embeddings.npy")
        if os.path.exists(unified_path):
            print(f"   Loading unified embeddings...")
            unified_embs = np.load(unified_path).astype('float32')
            n_samples, total_dim = unified_embs.shape

            # Split back into individual embeddings (each 512-dim)
            # Use np.ascontiguousarray to ensure C-contiguous (required by FAISS)
            fashionclip_embs = np.ascontiguousarray(unified_embs[:, :512], dtype=np.float32)
            style_embs = np.ascontiguousarray(unified_embs[:, 512:1024], dtype=np.float32)
            scene_embs = np.ascontiguousarray(unified_embs[:, 1024:1536], dtype=np.float32)

            print(f"   ✓ Unified: {unified_embs.shape} → split into 3×512-dim")
            print(f"   ✓ FashionCLIP: {fashionclip_embs.shape}")
            print(f"   ✓ Style: {style_embs.shape}")
            print(f"   ✓ Scene: {scene_embs.shape}")

            return fashionclip_embs, style_embs, scene_embs

        # Fallback to separate files (legacy support)
        print(f"   Unified embeddings not found, trying separate files...")
        fashionclip_path = os.path.join(self.data_dir, "fashionclip_embeddings.npy")
        style_path = os.path.join(self.data_dir, "style_embeddings.npy")
        scene_path = os.path.join(self.data_dir, "scene_embeddings.npy")
        
        # Check if separate files exist
        for path, name in [(fashionclip_path, "FashionCLIP"), 
                           (style_path, "Style"), 
                           (scene_path, "Scene")]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} embeddings not found: {path}")
        
        # Load as float32 and ensure C-contiguous (FAISS requirement)
        fashionclip_embs = np.ascontiguousarray(np.load(fashionclip_path).astype('float32'))
        style_embs = np.ascontiguousarray(np.load(style_path).astype('float32'))
        scene_embs = np.ascontiguousarray(np.load(scene_path).astype('float32'))
        
        print(f"   ✓ FashionCLIP: {fashionclip_embs.shape}")
        print(f"   ✓ Style: {style_embs.shape}")
        print(f"   ✓ Scene: {scene_embs.shape}")

        return fashionclip_embs, style_embs, scene_embs

    def _load_fashion_embeddings(self) -> np.ndarray:
        """
        Load fashion-only embeddings from disk.

        Returns:
            Fashion-CLIP embeddings array
        """
        print(f"\n📥 Loading fashion embeddings...")

        # Try fashion-only embeddings first
        fashion_path = os.path.join(self.data_dir, "fashionclip_embeddings.npy")
        if os.path.exists(fashion_path):
            fashion_embs = np.ascontiguousarray(np.load(fashion_path).astype('float32'))
            print(f"   ✓ Fashion embeddings: {fashion_embs.shape}")
            return fashion_embs

        # Fallback: extract from unified embeddings
        unified_path = os.path.join(self.data_dir, "unified_embeddings.npy")
        if os.path.exists(unified_path):
            print(f"   Loading fashion part from unified embeddings...")
            unified_embs = np.load(unified_path).astype('float32')
            fashion_embs = np.ascontiguousarray(unified_embs[:, :512], dtype=np.float32)
            print(f"   ✓ Fashion embeddings: {fashion_embs.shape} (extracted from unified)")
            return fashion_embs

        raise FileNotFoundError("Fashion embeddings not found in any format")
    
    def _build_single_index(
        self, 
        embeddings: np.ndarray, 
        name: str
    ) -> faiss.IndexFlatIP:
        """
        Build a FAISS index for a single embedding type.
        
        Args:
            embeddings: Numpy array of embeddings (n_samples, dimension)
            name: Name of the embedding type (for logging)
            
        Returns:
            FAISS IndexFlatIP index
        """
        print(f"\n🔨 Building {name} index...")
        
        # Get dimension
        n_samples, dimension = embeddings.shape
        print(f"   Vectors: {n_samples}, Dimension: {dimension}")
        
        # Ensure array is C-contiguous (required by FAISS)
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        
        # Normalize embeddings for cosine similarity
        # After normalization, inner product = cosine similarity
        faiss.normalize_L2(embeddings)
        print(f"   ✓ Embeddings normalized (L2)")
        
        # Create FAISS index (IndexFlatIP = Inner Product for exact search)
        index = faiss.IndexFlatIP(dimension)
        
        # Add embeddings to index
        index.add(embeddings)
        print(f"   ✓ Added {index.ntotal} vectors to index")
        
        return index
    
    def build_unified_index(self):
        """
        Build a single unified FAISS index containing all embeddings.

        Combines Fashion-CLIP, Style, and Scene embeddings into one 1536-dim index.
        This allows searching across all modalities simultaneously.
        """
        print(f"\n{'='*70}")
        print(f"🚀 Building Unified FAISS Index")
        print(f"{'='*70}")

        try:
            # Load embeddings
            fashionclip_embs, style_embs, scene_embs = self._load_embeddings()

            # Concatenate all embeddings horizontally
            print(f"\n🔗 Concatenating embeddings...")
            print(f"   Fashion-CLIP: {fashionclip_embs.shape}")
            print(f"   Style: {style_embs.shape}")
            print(f"   Scene: {scene_embs.shape}")

            # Concatenate along feature dimension (axis=1)
            # Ensure C-contiguous for FAISS
            unified_embs = np.ascontiguousarray(
                np.concatenate([fashionclip_embs, style_embs, scene_embs], axis=1),
                dtype=np.float32
            )
            print(f"   ✓ Unified: {unified_embs.shape}")

            # Build single unified index
            unified_index = self._build_single_index(unified_embs, "Unified (Fashion+Style+Scene)")

            # Save unified index
            print(f"\n💾 Saving unified FAISS index...")
            unified_index_path = os.path.join(self.data_dir, "unified.index")
            faiss.write_index(unified_index, unified_index_path)
            print(f"   ✓ unified.index")

            # Print summary
            print(f"\n{'='*70}")
            print(f"✅ Unified FAISS Index Built Successfully!")
            print(f"{'='*70}")
            print(f"\n📊 Index Statistics:")
            print(f"   - Total vectors: {unified_index.ntotal}")
            print(f"   - Vector dimension: {unified_index.d} (512×3)")
            print(f"   - Index type: IndexFlatIP (exact cosine similarity)")

            # Print file sizes
            print(f"\n📦 Index File Sizes:")
            filepath = os.path.join(self.data_dir, "unified.index")
            if os.path.exists(filepath):
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                print(f"   - unified.index: {size_mb:.2f} MB")

            print(f"\n✨ Unified vector store ready for multimodal retrieval!")
            print(f"{'='*70}\n")

        except Exception as e:
            print(f"\n❌ Error building unified index: {e}")
            raise

    def build_separate_indices(self):
        """
        Build separate FAISS indices for each embedding type.
        
        Creates three FAISS indices:
        - fashionclip.index: Main retrieval index
        - style.index: Style/aesthetic matching
        - scene.index: Scene/location matching
        """
        print(f"\n{'='*70}")
        print(f"🚀 Building Separate FAISS Indices")
        print(f"{'='*70}")
        
        try:
            # Load embeddings
            fashionclip_embs, style_embs, scene_embs = self._load_embeddings()
            
            # Build indices
            fashionclip_index = self._build_single_index(fashionclip_embs, "FashionCLIP")
            style_index = self._build_single_index(style_embs, "Style")
            scene_index = self._build_single_index(scene_embs, "Scene")
            
            # Save indices to disk
            print(f"\n💾 Saving FAISS indices...")
            
            fashionclip_index_path = os.path.join(self.data_dir, "fashionclip.index")
            style_index_path = os.path.join(self.data_dir, "style.index")
            scene_index_path = os.path.join(self.data_dir, "scene.index")
            
            faiss.write_index(fashionclip_index, fashionclip_index_path)
            faiss.write_index(style_index, style_index_path)
            faiss.write_index(scene_index, scene_index_path)
            
            print(f"   ✓ fashionclip.index")
            print(f"   ✓ style.index")
            print(f"   ✓ scene.index")
            
            # Print summary
            print(f"\n{'='*70}")
            print(f"✅ Separate FAISS Indices Built Successfully!")
            print(f"{'='*70}")
            print(f"\n📊 Index Statistics:")
            print(f"   - Total vectors per index: {fashionclip_index.ntotal}")
            print(f"   - Vector dimension: {fashionclip_index.d}")
            print(f"   - Index type: IndexFlatIP (exact cosine similarity)")
            
            # Print file sizes
            print(f"\n📦 Index File Sizes:")
            total_size = 0
            for filename in ["fashionclip.index", "style.index", "scene.index"]:
                filepath = os.path.join(self.data_dir, filename)
                if os.path.exists(filepath):
                    size_mb = os.path.getsize(filepath) / (1024 * 1024)
                    print(f"   - {filename}: {size_mb:.2f} MB")
                    total_size += size_mb
            
            print(f"\n💾 Total index size: {total_size:.2f} MB")
            print(f"\n✨ Separate vector stores ready for targeted retrieval!")
            print(f"{'='*70}\n")
            
        except Exception as e:
            print(f"\n❌ Error building separate indices: {e}")
            raise

    def build_fashion_index(self):
        """
        Build a dedicated FAISS index for Fashion-CLIP embeddings only.

        This creates a 512-dim index optimized for fashion-focused retrieval,
        used for initial candidate selection before re-ranking.
        """
        print(f"\n{'='*70}")
        print(f"🚀 Building Fashion-Only FAISS Index")
        print(f"{'='*70}")

        try:
            # Load fashion embeddings only
            fashion_embs = self._load_fashion_embeddings()

            # Build fashion index
            fashion_index = self._build_single_index(fashion_embs, "Fashion-CLIP (Retrieval)")

            # Save fashion index
            print(f"\n💾 Saving fashion FAISS index...")
            fashion_index_path = os.path.join(self.data_dir, "fashion.index")
            faiss.write_index(fashion_index, fashion_index_path)
            print(f"   ✓ fashion.index")

            # Print summary
            print(f"\n{'='*70}")
            print(f"✅ Fashion-Only FAISS Index Built Successfully!")
            print(f"{'='*70}")
            print(f"\n📊 Index Statistics:")
            print(f"   - Total vectors: {fashion_index.ntotal}")
            print(f"   - Vector dimension: {fashion_index.d} (512-dim)")
            print(f"   - Index type: IndexFlatIP (exact cosine similarity)")

            # Print file sizes
            print(f"\n📦 Index File Sizes:")
            filepath = os.path.join(self.data_dir, "fashion.index")
            if os.path.exists(filepath):
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                print(f"   - fashion.index: {size_mb:.2f} MB")

            print(f"\n✨ Fashion-only vector store ready for initial retrieval!")
            print(f"{'='*70}\n")

        except Exception as e:
            print(f"\n❌ Error building fashion index: {e}")
            raise

    def build_indices(self):
        """
        Build both unified and separate indices.

        This gives maximum flexibility:
        - Unified index for multimodal search
        - Separate indices for targeted search
        """
        print(f"🔄 Building both unified and separate indices...")

        # Build unified index first
        self.build_unified_index()

        # Then build separate indices
        self.build_separate_indices()

        print(f"\n🎯 All indices built! Choose your search strategy:")
        print(f"   • Unified (1536-dim): Multimodal search across all embeddings")
        print(f"   • Separate (512-dim each): Targeted search per modality")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Build FAISS vector indices from saved embeddings"
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing embedding files (default: data/processed)"
    )
    parser.add_argument(
        "--type",
        choices=["unified", "separate", "fashion", "both"],
        default="both",
        help="Type of index to build: unified (1536-dim), separate (3×512-dim), fashion (512-dim), or both"
    )
    
    args = parser.parse_args()
    
    # Build vector store
    builder = VectorStoreBuilder(data_dir=args.data_dir)

    if args.type == "unified":
        builder.build_unified_index()
    elif args.type == "separate":
        builder.build_separate_indices()
    elif args.type == "fashion":
        builder.build_fashion_index()
    else:  # both
        builder.build_indices()


if __name__ == "__main__":
    main()