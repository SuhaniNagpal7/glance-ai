"""
Fashion Image Indexer

Extracts multimodal embeddings and attributes from fashion images for semantic search.
Optimized with batch processing and parallel execution for performance.
"""

import os
import json
import numpy as np
from tqdm import tqdm
from typing import Dict, List
import argparse
from PIL import Image
import torch
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp

# Import from attributes folder
from .attributes.clip_embedder import get_embedding, FashionClipEmbedder
from .attributes.garment_embedder import detect_garments_with_colors
from .attributes.style_embedder import get_style_embedding, CLIPStyleEmbedder
from .attributes.scene_classifier import get_scene_embedding, CLIPSceneEmbedder


class ImageIndexer:
    """Fashion image indexer with batch processing and parallel garment detection."""
    
    def __init__(self, verbose: bool = False, batch_size: int = 32, fast_mode: bool = False) -> None:
        """
        Initialize fashion indexer with pre-loaded models.

        Args:
            verbose: Enable detailed progress logging
            batch_size: Batch size for embedding extraction
            fast_mode: Use faster settings with fewer colors
        """
        self.verbose = verbose
        self.batch_size = batch_size
        self.fast_mode = fast_mode
        print("🔧 Initializing Fashion Indexer...")
        
        # Pre-load models for batch processing
        print("   Loading models...")
        self.fashion_clip = FashionClipEmbedder()
        self.style_embedder = CLIPStyleEmbedder()
        self.scene_embedder = CLIPSceneEmbedder()
        
        # Pre-load garment detector to avoid thread-safety issues
        print("   Pre-loading garment detector...")
        from .attributes.garment_embedder import GroundingDINODetector
        self.garment_detector = GroundingDINODetector()
        print("   ✅ Models loaded")
        if fast_mode:
            print("   ⚡ Fast mode enabled (faster garment/color detection)")
    
    def index_image(self, image_path: str) -> Dict:
        """
        Extract multimodal embeddings and attributes from single image.

        Args:
            image_path: Path to image file

        Returns:
            Dict with embeddings, garments, colors, and metadata
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        result = {
            'fashionclip_embedding': None,
            'style_embedding': None,
            'scene_embedding': None,
            'metadata': {
                'image_path': image_path,
                'garments': [],
                'all_colors': [],
                'garments_with_colors': []
            }
        }
        
        try:
            # Extract Fashion-CLIP embedding
            if self.verbose:
                print(f"  Extracting Fashion-CLIP embedding...")
            result['fashionclip_embedding'] = get_embedding(image_path)
            
        except Exception as e:
            if self.verbose:
                print(f"  ⚠️  Fashion-CLIP error: {e}")
            result['fashionclip_embedding'] = np.zeros(512)
        
        try:
            # Get garments with colors
            if self.verbose:
                print(f"  Detecting garments and colors...")
            
            garments_with_colors = detect_garments_with_colors(image_path, n_colors=2)
            result['metadata']['garments_with_colors'] = garments_with_colors
            
            # Extract garment names
            garment_names = [item['garment'] for item in garments_with_colors]
            result['metadata']['garments'] = garment_names
            
            # Extract all unique colors
            all_colors = []
            for item in garments_with_colors:
                # Add primary color
                if item.get('primary_color') and item['primary_color'] != 'unknown':
                    all_colors.append(item['primary_color'])
                # Add all colors from the colors list
                for color_info in item.get('colors', []):
                    color_name = color_info.get('name', '')
                    if color_name and color_name not in all_colors:
                        all_colors.append(color_name)
            
            result['metadata']['all_colors'] = list(set(all_colors))  # Remove duplicates
            
        except Exception as e:
            if self.verbose:
                print(f"  ⚠️  Garment/color detection error: {e}")
            result['metadata']['garments_with_colors'] = []
            result['metadata']['garments'] = []
            result['metadata']['all_colors'] = []
        
        try:
            # Extract style embedding
            if self.verbose:
                print(f"  Extracting style embedding...")
            style_emb = get_style_embedding(image_path)
            result['style_embedding'] = style_emb
            result['metadata']['style_embedding'] = style_emb.tolist()  # Store in metadata for re-ranker

        except Exception as e:
            if self.verbose:
                print(f"  ⚠️  Style embedding error: {e}")
            result['style_embedding'] = np.zeros(512)
            result['metadata']['style_embedding'] = np.zeros(512).tolist()

        try:
            # Extract scene embedding
            if self.verbose:
                print(f"  Extracting scene embedding...")
            scene_emb = get_scene_embedding(image_path)
            result['scene_embedding'] = scene_emb
            result['metadata']['scene_embedding'] = scene_emb.tolist()  # Store in metadata for re-ranker

        except Exception as e:
            if self.verbose:
                print(f"  ⚠️  Scene embedding error: {e}")
            result['scene_embedding'] = np.zeros(512)
            result['metadata']['scene_embedding'] = np.zeros(512).tolist()
        
        # Ensure all embeddings are numpy arrays
        for key in ['fashionclip_embedding', 'style_embedding', 'scene_embedding']:
            if result[key] is not None:
                result[key] = np.array(result[key])
        
        return result
    
    def _process_embeddings_batch(self, image_paths: List[str]) -> tuple:
        """
        Process embeddings in batch (much faster).
        
        Returns:
            Tuple of (fashionclip_emb, style_emb, scene_emb) arrays
        """
        # Load all images
        images = []
        valid_indices = []
        for idx, path in enumerate(image_paths):
            try:
                img = Image.open(path).convert('RGB')
                images.append(img)
                valid_indices.append(idx)
            except Exception as e:
                if self.verbose:
                    print(f"Warning: Skipping {path}: {e}")
        
        if not images:
            n = len(image_paths)
            return np.zeros((n, 512)), np.zeros((n, 512)), np.zeros((n, 512))
        
        # Batch Fashion-CLIP embeddings
        fashionclip_embs = self.fashion_clip.embed_batch(image_paths, batch_size=self.batch_size)
        
        # Batch Style embeddings (using CLIP)
        style_embs = np.zeros((len(image_paths), 512))
        device = self.style_embedder.device
        processor = self.style_embedder.processor
        model = self.style_embedder.model
        
        for i in range(0, len(images), self.batch_size):
            batch_images = images[i:i+self.batch_size]
            batch_indices = valid_indices[i:i+self.batch_size]
            
            try:
                inputs = processor(images=batch_images, return_tensors="pt", padding=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    features = model.get_image_features(**inputs)
                    batch_embs = features.cpu().numpy()
                    # Normalize
                    norms = np.linalg.norm(batch_embs, axis=1, keepdims=True)
                    batch_embs = batch_embs / norms
                
                for j, idx in enumerate(batch_indices):
                    style_embs[idx] = batch_embs[j].flatten()
            except Exception as e:
                if self.verbose:
                    print(f"Style embedding batch error: {e}")
        
        # Batch Scene embeddings (using CLIP)
        scene_embs = np.zeros((len(image_paths), 512))
        device = self.scene_embedder.device
        processor = self.scene_embedder.processor
        model = self.scene_embedder.model
        
        for i in range(0, len(images), self.batch_size):
            batch_images = images[i:i+self.batch_size]
            batch_indices = valid_indices[i:i+self.batch_size]
            
            try:
                inputs = processor(images=batch_images, return_tensors="pt", padding=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    features = model.get_image_features(**inputs)
                    batch_embs = features.cpu().numpy()
                    # Normalize
                    norms = np.linalg.norm(batch_embs, axis=1, keepdims=True)
                    batch_embs = batch_embs / norms
                
                for j, idx in enumerate(batch_indices):
                    scene_embs[idx] = batch_embs[j].flatten()
            except Exception as e:
                if self.verbose:
                    print(f"Scene embedding batch error: {e}")
        
        return fashionclip_embs, style_embs, scene_embs
    
    def _process_garments_parallel(self, image_paths: List[str], max_workers: int = None) -> List[Dict]:
        """
        Process garment detection in parallel (OPTIMIZED with pre-loaded model).
        
        Args:
            image_paths: List of image paths
            max_workers: Number of parallel workers (default: CPU count)
            
        Returns:
            List of garment detection results (maintains order)
        """
        if max_workers is None:
            # For CPU-only: Use fewer workers to reduce lock contention overhead
            # The inference lock serializes model access, so too many workers just add overhead
            # 2-3 workers is optimal for CPU with lock contention
            max_workers = min(mp.cpu_count(), len(image_paths), 3)  # Cap at 3 for CPU efficiency
        
        def process_single(path):
            try:
                # Use pre-loaded detector instance to avoid thread conflicts
                # Fast mode: 1 color, Normal: 2 colors
                n_colors = 1 if self.fast_mode else 2
                return self.garment_detector.detect_garments_with_colors(path, n_colors=n_colors)
            except Exception as e:
                if self.verbose:
                    print(f"Garment detection error for {path}: {e}")
                return []
        
        # Use ThreadPoolExecutor with pre-loaded model
        # Process sequentially if only 1 worker (avoids threading issues)
        if max_workers == 1:
            results = []
            for path in tqdm(image_paths, desc="👔 Detecting garments", unit="img"):
                results.append(process_single(path))
            return results
        
        # Use threading for parallel processing
        results = [None] * len(image_paths)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_idx = {
                executor.submit(process_single, path): idx 
                for idx, path in enumerate(image_paths)
            }
            
            # Collect results in order
            for future in tqdm(as_completed(future_to_idx), total=len(image_paths), desc="👔 Detecting garments", unit="img"):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    if self.verbose:
                        print(f"Error processing {image_paths[idx]}: {e}")
                    results[idx] = []
        
        return results
    
    def index_dataset(self, image_dir: str, output_dir: str) -> None:
        """
        Index all images in directory with batch processing and parallel garment detection.

        Args:
            image_dir: Directory containing images to index
            output_dir: Directory to save embeddings and metadata
        """
        if not os.path.exists(image_dir):
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png'}
        image_files = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if any(f.lower().endswith(ext) for ext in image_extensions)
        ]
        
        if not image_files:
            print(f"❌ No image files found in {image_dir}")
            return
        
        print(f"\n📊 Found {len(image_files)} images to index")
        print(f"💾 Output directory: {output_dir}")
        print(f"⚡ Batch size: {self.batch_size}")
        print(f"🚀 Using optimized batch processing\n")
        
        # Step 1: Process embeddings in batches (FAST)
        print("📊 Step 1: Processing embeddings in batches...")
        fashionclip_embs, style_embs, scene_embs = self._process_embeddings_batch(image_files)
        
        # Step 2: Process garment detection in parallel (OPTIMIZED)
        print("\n👔 Step 2: Detecting garments and colors (parallel)...")
        # For CPU-only: Use 2-3 workers to minimize lock contention overhead
        # The inference lock serializes access, so more workers just add waiting overhead
        num_workers = min(mp.cpu_count(), len(image_files), 3)  # Cap at 3 for optimal CPU performance
        print(f"   Using {num_workers} parallel workers (optimized for CPU)")
        garments_results = self._process_garments_parallel(image_files, max_workers=num_workers)
        
        # Step 3: Combine results into metadata
        print("\n🔗 Step 3: Combining results...")
        metadata_dict: Dict[str, Dict] = {}
        successful = 0
        failed = 0
        
        for idx, image_path in enumerate(tqdm(image_files, desc="📝 Building metadata", unit="img")):
            image_filename = os.path.basename(image_path)
            
            try:
                garments_with_colors = garments_results[idx]
                
                # Extract garment names
                garment_names = [item['garment'] for item in garments_with_colors]
                
                # Extract all unique colors
                all_colors = []
                for item in garments_with_colors:
                    if item.get('primary_color') and item['primary_color'] != 'unknown':
                        all_colors.append(item['primary_color'])
                    for color_info in item.get('colors', []):
                        color_name = color_info.get('name', '')
                        if color_name and color_name not in all_colors:
                            all_colors.append(color_name)
                
                metadata_dict[image_filename] = {
                    'image_path': image_path,
                    'garments': garment_names,
                    'all_colors': list(set(all_colors)),
                    'garments_with_colors': garments_with_colors,
                    'style_embedding': style_embs[idx].tolist(),
                    'scene_embedding': scene_embs[idx].tolist()
                }
                
                successful += 1
                
            except Exception as e:
                failed += 1
                if self.verbose:
                    print(f"❌ Failed: {image_filename} - {e}")
                
                metadata_dict[image_filename] = {
                    'image_path': image_path,
                    'garments': [],
                    'all_colors': [],
                    'garments_with_colors': [],
                    'error': str(e)
                }
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert to numpy arrays (already arrays from batch processing)
        print(f"\n💾 Saving embeddings...")
        fashionclip_array = fashionclip_embs
        style_array = style_embs
        scene_array = scene_embs

        # Create unified embeddings by concatenating all three
        print(f"🔗 Creating unified embeddings...")
        print(f"   Fashion-CLIP: {fashionclip_array.shape}")
        print(f"   Style: {style_array.shape}")
        print(f"   Scene: {scene_array.shape}")

        unified_array = np.concatenate([fashionclip_array, style_array, scene_array], axis=1)
        print(f"   ✓ Unified: {unified_array.shape}")

        # Save unified numpy array
        np.save(os.path.join(output_dir, "unified_embeddings.npy"), unified_array)

        # Save individual embeddings for separate retrieval
        np.save(os.path.join(output_dir, "fashionclip_embeddings.npy"), fashionclip_array)
        np.save(os.path.join(output_dir, "style_embeddings.npy"), style_array)
        np.save(os.path.join(output_dir, "scene_embeddings.npy"), scene_array)
 
        # Save metadata
        with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
            json.dump(metadata_dict, f, indent=2)
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"✅ Indexing Complete!")
        print(f"{'='*70}")
        print(f"📊 Total images: {len(image_files)}")
        print(f"   ✓ Successful: {successful}")
        print(f"   ✗ Failed: {failed}")
        print(f"\n📁 Output: {output_dir}")
        print(f"\n📦 Embedding shapes:")
        print(f"   - Unified: {unified_array.shape} (1536-dim: 512×3)")
        print(f"   - Individual: {fashionclip_array.shape} each")
        
        # File sizes
        total_size = 0
        for filename in ["unified_embeddings.npy", "metadata.json"]:
            filepath = os.path.join(output_dir, filename)
            if os.path.exists(filepath):
                size = os.path.getsize(filepath) / (1024 * 1024)
                print(f"   - {filename}: {size:.2f} MB")
                total_size += size
        
        print(f"\n💾 Total size: {total_size:.2f} MB")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index fashion images")
    parser.add_argument("--input", required=True, help="Input directory with images")
    parser.add_argument("--output", default="data/processed", help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for embeddings (default: 32)")
    parser.add_argument("--fast", action="store_true", help="Fast mode: fewer colors per garment (faster but less detailed)")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers for garment detection (default: 3, use 1 for sequential)")
    
    args = parser.parse_args()
    
    indexer = ImageIndexer(verbose=args.verbose, batch_size=args.batch_size, fast_mode=args.fast)
    
    # Override workers if specified
    if args.workers is not None:
        print(f"⚠️  Using {args.workers} worker(s) as specified")
        # Temporarily override the worker count
        original_method = indexer._process_garments_parallel
        def override_workers(image_paths, max_workers=None):
            return original_method(image_paths, max_workers=args.workers)
        indexer._process_garments_parallel = override_workers
    
    indexer.index_dataset(args.input, args.output)