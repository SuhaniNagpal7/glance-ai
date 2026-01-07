#!/usr/bin/env python3
"""
Select 800 diverse images from Fashionpedia dataset

Selection criteria:
- Environment: Office, urban streets, parks, home settings
- Clothing Types: Formal, Casual, Outerwear
- Color Theory: Wide palette of garment colors
"""

import os
import json
import shutil
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import argparse


class DatasetSelector:
    """Select diverse images from Fashionpedia dataset."""
    
    def __init__(self, data_dir: str = "data/fashionpedia", output_dir: str = "data/raw_images", target_images: int = 800):
        """
        Initialize selector.
        
        Args:
            data_dir: Directory containing Fashionpedia dataset
            output_dir: Directory to save selected images
            target_images: Number of images to select (default: 800)
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.target_images = target_images
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Category mappings for filtering
        self.formal_categories = {
            'blazer', 'suit', 'dress shirt', 'button-down', 'dress', 
            'formal dress', 'suit jacket', 'blazer jacket', 'shirt',
            'button down shirt', 'dress shirt', 'formal shirt'
        }
        self.casual_categories = {
            't-shirt', 'tshirt', 'hoodie', 'sweatshirt', 'jeans', 
            'casual pants', 'casual shirt', 'polo shirt', 't shirt',
            'tee', 'sweater', 'pullover'
        }
        self.outerwear_categories = {
            'jacket', 'coat', 'parka', 'raincoat', 'overcoat', 
            'windbreaker', 'blazer', 'cardigan', 'outerwear',
            'winter coat', 'trench coat'
        }
        
        # Environment keywords (from attributes or image context)
        self.office_keywords = {'office', 'indoor', 'professional', 'business', 'corporate', 'work', 'workplace'}
        self.urban_keywords = {'street', 'urban', 'city', 'outdoor', 'sidewalk', 'downtown', 'urban', 'cityscape'}
        self.park_keywords = {'park', 'outdoor', 'nature', 'grass', 'bench', 'garden', 'outdoor', 'nature'}
        self.home_keywords = {'home', 'indoor', 'living room', 'bedroom', 'house', 'domestic', 'indoor', 'residential'}
        
        # Color attributes (expanded palette)
        self.color_attributes = {
            'red', 'blue', 'green', 'yellow', 'black', 'white', 'gray', 'grey',
            'brown', 'pink', 'purple', 'orange', 'beige', 'navy', 'burgundy',
            'maroon', 'crimson', 'scarlet', 'azure', 'teal', 'olive', 'emerald',
            'lime', 'golden', 'amber', 'ivory', 'cream', 'silver', 'slate',
            'tan', 'khaki', 'coffee', 'rose', 'coral', 'salmon', 'violet',
            'lavender', 'plum', 'rust', 'copper', 'peach', 'charcoal', 'ebony',
            'turquoise', 'cyan', 'magenta', 'indigo', 'crimson', 'coral', 'mint'
        }
    
    def load_annotations(self) -> dict:
        """Load Fashionpedia annotations JSON."""
        annotations_path = self.data_dir / "instances_attributes_train2020.json"
        
        if not annotations_path.exists():
            raise FileNotFoundError(f"Annotations not found: {annotations_path}")
        
        print(f"📖 Loading annotations from {annotations_path}...")
        with open(annotations_path, 'r') as f:
            annotations = json.load(f)
        
        print(f"✅ Loaded annotations:")
        print(f"   Images: {len(annotations.get('images', []))}")
        print(f"   Annotations: {len(annotations.get('annotations', []))}")
        print(f"   Categories: {len(annotations.get('categories', []))}")
        print(f"   Attributes: {len(annotations.get('attributes', []))}")
        
        return annotations
    
    def build_maps(self, annotations: dict) -> tuple:
        """Build category and attribute mappings."""
        category_map = {}
        for cat in annotations.get('categories', []):
            category_map[cat['id']] = cat['name'].lower()
        
        attribute_map = {}
        for attr in annotations.get('attributes', []):
            attribute_map[attr['id']] = attr['name'].lower()
        
        # Pre-build annotation lookup by image_id (much faster than list comprehension)
        annotations_by_image = defaultdict(list)
        for ann in annotations.get('annotations', []):
            annotations_by_image[ann['image_id']].append(ann)
        
        return category_map, attribute_map, annotations_by_image
    
    def analyze_image(self, image: dict, annotations_by_image: dict, category_map: dict, attribute_map: dict) -> dict:
        """
        Analyze an image to extract metadata for filtering (OPTIMIZED).
        
        Returns:
            Dictionary with: clothing_types, colors, environment_hints, etc.
        """
        image_id = image['id']
        image_annotations = annotations_by_image.get(image_id, [])  # Fast dictionary lookup
        
        # Extract clothing types from categories
        clothing_types = set()
        colors = set()
        attributes_found = set()
        
        # Pre-compile text for environment detection
        filename_lower = image.get('file_name', '').lower()
        all_text_parts = [filename_lower]
        
        for ann in image_annotations:
            # Get category
            cat_id = ann.get('category_id')
            if cat_id and cat_id in category_map:
                cat_name = category_map[cat_id]
                clothing_types.add(cat_name)
            
            # Get attributes (including colors)
            attr_ids = ann.get('attribute_ids', [])
            for attr_id in attr_ids:
                if attr_id in attribute_map:
                    attr_name = attribute_map[attr_id]
                    attributes_found.add(attr_name)
                    all_text_parts.append(attr_name)  # For environment detection
                    
                    # Check if it's a color (optimized: check once)
                    attr_lower = attr_name.lower()
                    for color in self.color_attributes:
                        if color in attr_lower:
                            colors.add(color)
                            break  # Found a color, move on
        
        # Determine clothing style (optimized: single pass)
        is_formal = False
        is_casual = False
        is_outerwear = False
        
        for ct in clothing_types:
            if not is_formal:
                is_formal = any(formal in ct for formal in self.formal_categories)
            if not is_casual:
                is_casual = any(casual in ct for casual in self.casual_categories)
            if not is_outerwear:
                is_outerwear = any(outer in ct for outer in self.outerwear_categories)
            if is_formal and is_casual and is_outerwear:
                break  # All found, no need to continue
        
        # Environment hints (optimized: single pass through text)
        all_text = ' '.join(all_text_parts)
        environment_hints = []
        
        # Single pass check for all environments
        if any(kw in all_text for kw in self.office_keywords):
            environment_hints.append('office')
        if any(kw in all_text for kw in self.urban_keywords):
            environment_hints.append('urban')
        if any(kw in all_text for kw in self.park_keywords):
            environment_hints.append('park')
        if any(kw in all_text for kw in self.home_keywords):
            environment_hints.append('home')
        
        return {
            'image_id': image_id,
            'file_name': image.get('file_name', ''),
            'clothing_types': list(clothing_types),
            'colors': list(colors),
            'is_formal': is_formal,
            'is_casual': is_casual,
            'is_outerwear': is_outerwear,
            'environment_hints': environment_hints if environment_hints else ['unknown'],
            'num_annotations': len(image_annotations),
            'attributes': list(attributes_found)
        }
    
    def select_diverse_images(self, images: list, annotations: dict) -> list:
        """
        Select 800 diverse images based on variation criteria.
        
        Strategy:
        1. Ensure coverage across environments (office, urban, park, home)
        2. Ensure coverage across clothing types (formal, casual, outerwear)
        3. Maximize color diversity
        4. Fill remaining slots with diverse images
        """
        print(f"\n🔍 Analyzing {len(images)} images for diversity...")
        
        category_map, attribute_map, annotations_by_image = self.build_maps(annotations)
        
        # Analyze all images (optimized with pre-built lookup)
        analyzed_images = []
        for image in tqdm(images, desc="Analyzing images"):
            analysis = self.analyze_image(image, annotations_by_image, category_map, attribute_map)
            analyzed_images.append(analysis)
        
        # Build selection buckets
        selected = []
        used_ids = set()
        
        # Target distribution
        target_per_environment = self.target_images // 4  # ~200 per environment
        target_per_clothing = self.target_images // 3     # ~267 per clothing type
        
        # Bucket 1: Environment diversity
        print(f"\n📊 Selecting images by environment...")
        env_buckets = {
            'office': [],
            'urban': [],
            'park': [],
            'home': []
        }
        
        for img in analyzed_images:
            for env in img['environment_hints']:
                if env in env_buckets:
                    env_buckets[env].append(img)
        
        # Select from each environment
        for env, bucket in env_buckets.items():
            selected_from_env = min(target_per_environment, len(bucket))
            for img in bucket[:selected_from_env]:
                if img['image_id'] not in used_ids:
                    selected.append(img)
                    used_ids.add(img['image_id'])
        
        print(f"   Selected {len(selected)} images from environment buckets")
        
        # Bucket 2: Clothing type diversity
        print(f"\n👔 Selecting images by clothing type...")
        clothing_buckets = {
            'formal': [img for img in analyzed_images if img['is_formal']],
            'casual': [img for img in analyzed_images if img['is_casual']],
            'outerwear': [img for img in analyzed_images if img['is_outerwear']]
        }
        
        for clothing_type, bucket in clothing_buckets.items():
            needed = target_per_clothing - sum(1 for img in selected 
                                             if (clothing_type == 'formal' and img['is_formal']) or
                                                (clothing_type == 'casual' and img['is_casual']) or
                                                (clothing_type == 'outerwear' and img['is_outerwear']))
            
            for img in bucket:
                if len(selected) >= self.target_images:
                    break
                if img['image_id'] not in used_ids and needed > 0:
                    selected.append(img)
                    used_ids.add(img['image_id'])
                    needed -= 1
        
        print(f"   Selected {len(selected)} images from clothing type buckets")
        
        # Bucket 3: Color diversity
        print(f"\n🎨 Selecting images by color diversity...")
        color_counts = defaultdict(int)
        
        # Score remaining images by color diversity
        remaining = [img for img in analyzed_images if img['image_id'] not in used_ids]
        remaining.sort(key=lambda x: (
            -len(x['colors']),  # More colors = better
            -len(x['clothing_types']),  # More clothing types = better
            -x['num_annotations']  # More annotations = better
        ), reverse=True)
        
        for img in remaining:
            if len(selected) >= self.target_images:
                break
            
            # Check if this image adds color diversity
            adds_diversity = False
            for color in img['colors']:
                if color_counts[color] < 10:  # Limit per color
                    adds_diversity = True
                    break
            
            if adds_diversity or len(img['colors']) > 0:
                selected.append(img)
                used_ids.add(img['image_id'])
                for color in img['colors']:
                    color_counts[color] += 1
        
        print(f"   Selected {len(selected)} images from color diversity bucket")
        
        # Bucket 4: Fill remaining slots with diverse images
        print(f"\n🔄 Filling remaining slots...")
        remaining = [img for img in analyzed_images if img['image_id'] not in used_ids]
        remaining.sort(key=lambda x: (
            -len(x['colors']),
            -len(x['clothing_types']),
            -len(x['environment_hints']),
            -x['num_annotations']
        ), reverse=True)
        
        for img in remaining:
            if len(selected) >= self.target_images:
                break
            selected.append(img)
            used_ids.add(img['image_id'])
        
        print(f"\n✅ Selected {len(selected)} diverse images")
        
        # Print statistics
        self._print_selection_stats(selected)
        
        return selected[:self.target_images]
    
    def _print_selection_stats(self, selected: list):
        """Print statistics about selected images."""
        env_counts = defaultdict(int)
        clothing_counts = {'formal': 0, 'casual': 0, 'outerwear': 0}
        color_counts = defaultdict(int)
        
        for img in selected:
            for env in img['environment_hints']:
                if env != 'unknown':
                    env_counts[env] += 1
            if img['is_formal']:
                clothing_counts['formal'] += 1
            if img['is_casual']:
                clothing_counts['casual'] += 1
            if img['is_outerwear']:
                clothing_counts['outerwear'] += 1
            for color in img['colors']:
                color_counts[color] += 1
        
        print(f"\n📊 Selection Statistics:")
        print(f"   Environments:")
        for env, count in sorted(env_counts.items()):
            print(f"      {env}: {count}")
        print(f"   Clothing Types:")
        for ct, count in clothing_counts.items():
            print(f"      {ct}: {count}")
        print(f"   Unique Colors: {len(color_counts)}")
        top_colors = sorted(color_counts.items(), key=lambda x: x[1], reverse=True)[:15]
        print(f"   Top Colors: {dict(top_colors)}")
    
    def copy_selected_images(self, selected_images: list):
        """Copy selected images to raw_images folder."""
        print(f"\n📋 Copying {len(selected_images)} images to {self.output_dir}...")
        
        # Find images directory
        possible_image_dirs = [
            self.data_dir / "train2020",
            self.data_dir / "train",
            self.data_dir / "images",
            self.data_dir / "val_test2020"
        ]
        
        images_dir = None
        for possible_dir in possible_image_dirs:
            if possible_dir.exists() and possible_dir.is_dir():
                image_files = list(possible_dir.glob("*.jpg")) + list(possible_dir.glob("*.png"))
                if len(image_files) > 0:
                    images_dir = possible_dir
                    print(f"✅ Found images directory: {images_dir} ({len(image_files)} images)")
                    break
        
        if not images_dir:
            raise FileNotFoundError(f"Images directory not found. Checked: {possible_image_dirs}")
        
        copied = 0
        failed = 0
        
        for img_info in tqdm(selected_images, desc="Copying images"):
            source_path = images_dir / img_info['file_name']
            dest_path = self.output_dir / img_info['file_name']
            
            try:
                if source_path.exists():
                    shutil.copy2(source_path, dest_path)
                    copied += 1
                else:
                    print(f"⚠️  Image not found: {source_path}")
                    failed += 1
            except Exception as e:
                print(f"❌ Failed to copy {source_path}: {e}")
                failed += 1
        
        print(f"\n✅ Copied {copied} images")
        if failed > 0:
            print(f"⚠️  Failed to copy {failed} images")
    
    def cleanup_fashionpedia_folder(self):
        """Delete the Fashionpedia folder after extraction (to save disk space)."""
        print(f"\n🧹 Cleaning up Fashionpedia folder...")
        print(f"   Deleting: {self.data_dir}")
        
        try:
            import shutil
            if self.data_dir.exists():
                shutil.rmtree(self.data_dir)
                print(f"✅ Deleted Fashionpedia folder (saved disk space)")
            else:
                print(f"⚠️  Fashionpedia folder not found: {self.data_dir}")
        except Exception as e:
            print(f"⚠️  Failed to delete Fashionpedia folder: {e}")
            print(f"   You can manually delete: {self.data_dir}")
    
    def run(self, cleanup: bool = True):
        """
        Main execution function.
        
        Args:
            cleanup: If True, delete Fashionpedia folder after extraction (default: True)
        """
        print(f"\n{'='*70}")
        print(f"🎯 Fashionpedia Dataset Selector")
        print(f"{'='*70}")
        print(f"Target: {self.target_images} diverse images")
        print(f"Output: {self.output_dir}")
        print(f"{'='*70}\n")
        
        # Step 1: Load annotations
        annotations = self.load_annotations()
        
        images = annotations.get('images', [])
        if not images:
            raise ValueError("No images found in annotations")
        
        # Step 2: Select diverse images
        selected_images = self.select_diverse_images(images, annotations)
        
        # Step 3: Copy selected images
        self.copy_selected_images(selected_images)
        
        # Step 4: Cleanup Fashionpedia folder (optional)
        if cleanup:
            self.cleanup_fashionpedia_folder()
        
        print(f"\n{'='*70}")
        print(f"✅ Complete! {len(selected_images)} images saved to:")
        print(f"   {self.output_dir}")
        if cleanup:
            print(f"   Fashionpedia folder cleaned up (disk space saved)")
        print(f"{'='*70}\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Select diverse images from Fashionpedia dataset"
    )
    parser.add_argument(
        "--data-dir",
        default="data/fashionpedia",
        help="Directory containing Fashionpedia dataset (default: data/fashionpedia)"
    )
    parser.add_argument(
        "--output-dir",
        default="data/raw_images",
        help="Output directory for selected images (default: data/raw_images)"
    )
    parser.add_argument(
        "--target-images",
        type=int,
        default=800,
        help="Number of images to select (default: 800)"
    )
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Keep Fashionpedia folder after extraction (default: delete to save space)"
    )
    
    args = parser.parse_args()
    
    selector = DatasetSelector(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        target_images=args.target_images
    )
    
    selector.run(cleanup=not args.no_cleanup)


if __name__ == "__main__":
    main()

