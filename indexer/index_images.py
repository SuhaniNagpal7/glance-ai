"""
Main Image Indexer Script

Indexes fashion images by extracting all attributes and embeddings.
"""

import os
import json
import numpy as np
from tqdm import tqdm
from typing import Dict, List
import argparse

# Import from attributes folder
from .attributes.clip_embedder import get_embedding
from .attributes.garment_embedder import detect_garments_with_colors
from .attributes.style_embedder import get_style_embedding
from .attributes.scene_classifier import get_scene_embedding


class ImageIndexer:
    """
    Fashion Image Indexer
    
    Extracts all attributes and embeddings from fashion images for indexing.
    """
    
    def __init__(self, verbose: bool = False) -> None:
        """Initialize the Fashion Indexer."""
        self.verbose = verbose
        print("🔧 Initializing Fashion Indexer...")
    
    def index_image(self, image_path: str) -> Dict:
        """
        Index a single image by extracting all attributes and embeddings.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing all extracted attributes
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
    
    def index_dataset(self, image_dir: str, output_dir: str) -> None:
        """
        Index all images in a directory.
        
        Args:
            image_dir: Directory containing images to index
            output_dir: Directory to save indexed data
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
        print(f"💾 Output directory: {output_dir}\n")
        
        # Initialize storage
        fashionclip_embeddings: List[np.ndarray] = []
        style_embeddings: List[np.ndarray] = []
        scene_embeddings: List[np.ndarray] = []
        metadata_dict: Dict[str, Dict] = {}
        
        # Process each image
        successful = 0
        failed = 0
        
        for image_path in tqdm(image_files, desc="🔄 Indexing images", unit="img"):
            image_filename = os.path.basename(image_path)
            
            try:
                result = self.index_image(image_path)
                
                # Append embeddings
                fashionclip_embeddings.append(result['fashionclip_embedding'])
                style_embeddings.append(result['style_embedding'])
                scene_embeddings.append(result['scene_embedding'])
                
                # Store metadata
                metadata_dict[image_filename] = result['metadata']
                
                successful += 1
                
            except Exception as e:
                failed += 1
                tqdm.write(f"❌ Failed: {image_filename} - {e}")
                
                # Add zero vectors for failed images
                fashionclip_embeddings.append(np.zeros(512))
                style_embeddings.append(np.zeros(512))
                scene_embeddings.append(np.zeros(512))
                metadata_dict[image_filename] = {
                    'image_path': image_path,
                    'garments': [],
                    'all_colors': [],
                    'garments_with_colors': [],
                    'error': str(e)
                }
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert to numpy arrays
        print(f"\n💾 Saving embeddings...")
        fashionclip_array = np.array(fashionclip_embeddings)
        style_array = np.array(style_embeddings)
        scene_array = np.array(scene_embeddings)

        # Create unified embeddings by concatenating all three
        print(f"🔗 Creating unified embeddings...")
        print(f"   Fashion-CLIP: {fashionclip_array.shape}")
        print(f"   Style: {style_array.shape}")
        print(f"   Scene: {scene_array.shape}")

        unified_array = np.concatenate([fashionclip_array, style_array, scene_array], axis=1)
        print(f"   ✓ Unified: {unified_array.shape}")

        # Save unified numpy array
        np.save(os.path.join(output_dir, "unified_embeddings.npy"), unified_array)
        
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
    
    args = parser.parse_args()
    
    indexer = ImageIndexer(verbose=args.verbose)
    indexer.index_dataset(args.input, args.output)