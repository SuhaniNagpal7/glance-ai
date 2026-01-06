"""
ResNet-based Color Detector for Garment Images

Uses ResNet for feature extraction and color analysis to detect dominant colors.
"""

import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, lab2rgb, rgb2hsv
from transformers import CLIPProcessor, CLIPModel
from typing import List, Dict, Tuple


class ColorDetector:
    """Color detection using ResNet features and K-means clustering."""

    _instance = None

    def __new__(cls):
        """Singleton pattern to ensure model loads only once."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize ResNet model for color detection."""
        if self._initialized:
            return

        try:
            print("Loading ResNet color detection model...")
            
            # Load pre-trained ResNet18 (lighter than ResNet50)
            try:
                # Try new API (torchvision >= 0.13)
                self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            except AttributeError:
                # Fallback to old API
                self.model = models.resnet18(pretrained=True)
            self.model.eval()
            
            # Remove the final classification layer to get features
            self.model = nn.Sequential(*list(self.model.children())[:-1])
            
            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = self.model.to(self.device)
            
            # Image preprocessing for ResNet
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            # Color name mapping
            self.color_names = self._init_color_names()
            
            self._initialized = True
            print(f"ResNet color detector loaded on {self.device}")

        except Exception as e:
            raise RuntimeError(f"Failed to load ResNet model: {e}")

    def detect_color(self, image_path: str, n_colors: int = 3) -> Dict:
        """
        Detect dominant color(s) in a garment image.

        Args:
            image_path: Path to cropped garment image
            n_colors: Number of dominant colors to detect (default: 3)

        Returns:
            Dictionary with color information:
            {
                'primary_color': 'red',
                'primary_rgb': [255, 0, 0],
                'colors': [
                    {'name': 'red', 'rgb': [255, 0, 0], 'percentage': 45.2},
                    {'name': 'blue', 'rgb': [0, 0, 255], 'percentage': 30.1},
                    ...
                ]
            }

        Raises:
            FileNotFoundError: If image doesn't exist
            ValueError: If image processing fails
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Extract dominant colors using K-means on pixel values
            colors = self._extract_dominant_colors(image, n_colors)
            
            # Get primary color
            primary_color = colors[0] if colors else None
            
            return {
                'primary_color': primary_color['name'] if primary_color else 'unknown',
                'primary_rgb': primary_color['rgb'] if primary_color else [0, 0, 0],
                'colors': colors
            }

        except Exception as e:
            raise ValueError(f"Failed to detect color in {image_path}: {e}")

    def _extract_dominant_colors(self, image: Image.Image, n_colors: int = 3) -> List[Dict]:
        """
        Extract dominant colors from image using K-means clustering in LAB color space.

        Args:
            image: PIL Image
            n_colors: Number of colors to extract

        Returns:
            List of color dictionaries sorted by dominance
        """
        # Resize image for faster processing (keep aspect ratio)
        max_size = 300
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        img_array = np.array(image).astype(np.float32) / 255.0
        
        # Convert RGB to LAB color space (perceptually uniform)
        lab_array = rgb2lab(img_array)
        h, w, c = lab_array.shape
        
        # Reshape to (pixels, LAB)
        pixels_lab = lab_array.reshape(-1, 3)
        pixels_rgb = img_array.reshape(-1, 3)
        
        # Convert to HSV to check saturation
        hsv_array = rgb2hsv(img_array)
        pixels_hsv = hsv_array.reshape(-1, 3)
        saturation = pixels_hsv[:, 1]  # Saturation channel
        value = pixels_hsv[:, 2]  # Value (brightness) channel
        
        # Calculate chroma (colorfulness) in LAB space
        chroma = np.sqrt(pixels_lab[:, 1]**2 + pixels_lab[:, 2]**2)
        
        # Filter: remove very dark (value < 0.1) and very light (value > 0.95) pixels
        # But keep pixels with good saturation or chroma
        lightness = pixels_lab[:, 0]
        mask = (
            ((lightness > 5) & (lightness < 95)) |  # Normal lightness range
            (saturation > 0.2) |  # OR has good saturation
            (chroma > 15)  # OR has good chroma (colorful)
        ) & (value > 0.05) & (value < 0.98)  # But not pure black/white
        
        filtered_pixels_lab = pixels_lab[mask]
        filtered_pixels_rgb = pixels_rgb[mask]
        filtered_saturation = saturation[mask]
        filtered_chroma = chroma[mask]
        
        if len(filtered_pixels_lab) < n_colors * 5:
            # If too few pixels, be more lenient
            mask = (lightness > 3) & (lightness < 97) & (value > 0.03) & (value < 0.99)
            filtered_pixels_lab = pixels_lab[mask]
            filtered_pixels_rgb = pixels_rgb[mask]
            filtered_saturation = saturation[mask]
            filtered_chroma = chroma[mask]
        
        if len(filtered_pixels_lab) == 0:
            # Fallback: use all pixels except pure black/white
            mask = (value > 0.05) & (value < 0.95)
            filtered_pixels_lab = pixels_lab[mask]
            filtered_pixels_rgb = pixels_rgb[mask]
            filtered_saturation = saturation[mask]
            filtered_chroma = chroma[mask]
        
        if len(filtered_pixels_lab) < n_colors:
            return [{'name': 'unknown', 'rgb': [0, 0, 0], 'percentage': 100.0}]
        
        # Apply K-means clustering in LAB space (perceptually uniform)
        n_clusters = min(n_colors, len(filtered_pixels_lab))
        if n_clusters == 0:
            return [{'name': 'unknown', 'rgb': [0, 0, 0], 'percentage': 100.0}]
        
        # Weight pixels by saturation/chroma to prioritize colorful pixels
        # Create weights: higher weight for more colorful pixels
        weights = 1.0 + (filtered_saturation * 2.0) + (filtered_chroma / 50.0)
        weights = np.clip(weights, 0.5, 3.0)  # Cap weights
        
        # Use k-means++ initialization for better results
        # Note: sample_weight might not be supported in all sklearn versions
        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20, init='k-means++')
            kmeans.fit(filtered_pixels_lab, sample_weight=weights)
        except TypeError:
            # Fallback if sample_weight not supported - use weighted sampling instead
            # Sample more colorful pixels
            n_samples = min(len(filtered_pixels_lab), 10000)
            indices = np.random.choice(len(filtered_pixels_lab), size=n_samples, p=weights/weights.sum(), replace=False)
            sampled_pixels = filtered_pixels_lab[indices]
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20, init='k-means++')
            kmeans.fit(sampled_pixels)
            # Now fit on all data with initialized centers
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=1, init=kmeans.cluster_centers_)
            kmeans.fit(filtered_pixels_lab)
        
        # Get cluster centers in LAB space, convert back to RGB
        dominant_colors_lab = kmeans.cluster_centers_
        
        # Convert LAB cluster centers back to RGB
        dominant_colors_rgb = []
        for lab_color in dominant_colors_lab:
            # Reshape for conversion
            lab_reshaped = lab_color.reshape(1, 1, 3)
            rgb_reshaped = lab2rgb(lab_reshaped)
            rgb_color = (rgb_reshaped[0, 0] * 255).astype(int)
            # Clamp to valid RGB range
            rgb_color = np.clip(rgb_color, 0, 255)
            dominant_colors_rgb.append(rgb_color)
        
        dominant_colors = np.array(dominant_colors_rgb)
        
        # Get labels for each pixel to calculate percentages
        labels = kmeans.labels_
        unique_labels, counts = np.unique(labels, return_counts=True)
        percentages = (counts / len(labels)) * 100
        
        # Calculate average saturation/chroma for each cluster to prioritize colorful ones
        cluster_scores = []
        for label_id in unique_labels:
            cluster_mask = labels == label_id
            avg_saturation = np.mean(filtered_saturation[cluster_mask])
            avg_chroma = np.mean(filtered_chroma[cluster_mask])
            # Score: prioritize colorfulness more heavily
            colorfulness_score = (avg_saturation * 2.0) + (avg_chroma / 30.0)
            # Also consider percentage but weight it less
            percentage_weight = percentages[np.where(unique_labels == label_id)[0][0]] / 100.0
            combined_score = colorfulness_score * 2.0 + percentage_weight
            cluster_scores.append(combined_score)
        
        # Sort by combined score (most colorful first)
        cluster_indices = np.argsort([-s for s in cluster_scores])
        dominant_colors = dominant_colors[cluster_indices]
        percentages = percentages[cluster_indices]
        
        # If the most dominant color is very gray (low chroma), try to find more colorful alternatives
        # Check if top color is actually gray
        top_color_rgb = dominant_colors[0]
        top_rgb_norm = top_color_rgb.astype(np.float32) / 255.0
        top_lab = rgb2lab(top_rgb_norm.reshape(1, 1, 3))[0, 0]
        top_chroma = np.sqrt(top_lab[1]**2 + top_lab[2]**2)
        
        # If top color is gray but there are more colorful options, prefer them
        if top_chroma < 8 and len(dominant_colors) > 1:
            # Find the most colorful alternative
            for i in range(1, len(dominant_colors)):
                alt_rgb_norm = dominant_colors[i].astype(np.float32) / 255.0
                alt_lab = rgb2lab(alt_rgb_norm.reshape(1, 1, 3))[0, 0]
                alt_chroma = np.sqrt(alt_lab[1]**2 + alt_lab[2]**2)
                if alt_chroma > 15:  # If significantly more colorful
                    # Swap to prioritize colorful color
                    dominant_colors[[0, i]] = dominant_colors[[i, 0]]
                    percentages[[0, i]] = percentages[[i, 0]]
                    break
        
        # Create color info list and merge same color names
        color_dict = {}
        for color_rgb, percentage in zip(dominant_colors, percentages):
            color_name = self._rgb_to_color_name(color_rgb)
            
            if color_name in color_dict:
                # Merge percentages for same color name, average RGB
                existing = color_dict[color_name]
                total_percentage = existing['percentage'] + float(percentage)
                # Weighted average RGB
                weight1 = existing['percentage'] / total_percentage
                weight2 = float(percentage) / total_percentage
                avg_rgb = (
                    existing['rgb'][0] * weight1 + color_rgb[0] * weight2,
                    existing['rgb'][1] * weight1 + color_rgb[1] * weight2,
                    existing['rgb'][2] * weight1 + color_rgb[2] * weight2
                )
                color_dict[color_name] = {
                    'name': color_name,
                    'rgb': [int(avg_rgb[0]), int(avg_rgb[1]), int(avg_rgb[2])],
                    'percentage': total_percentage
                }
            else:
                color_dict[color_name] = {
                    'name': color_name,
                    'rgb': color_rgb.tolist(),
                    'percentage': float(percentage)
                }
        
        # Convert to list and sort by percentage (most dominant first)
        color_info = list(color_dict.values())
        color_info.sort(key=lambda x: x['percentage'], reverse=True)
        
        return color_info

    def _rgb_to_color_name(self, rgb: np.ndarray) -> str:
        """
        Map RGB values to color name using perceptually uniform LAB color space.
        Prioritizes colorful names over gray/neutral names.

        Args:
            rgb: RGB array [R, G, B]

        Returns:
            Color name string
        """
        # Convert input RGB to LAB
        rgb_normalized = rgb.astype(np.float32) / 255.0
        rgb_reshaped = rgb_normalized.reshape(1, 1, 3)
        lab_input = rgb2lab(rgb_reshaped)[0, 0]
        
        # Calculate chroma (colorfulness)
        chroma = np.sqrt(lab_input[1]**2 + lab_input[2]**2)
        
        # If very low chroma (< 10), it's likely gray/neutral
        is_neutral = chroma < 10
        
        # Calculate distance in LAB space (perceptually uniform)
        min_dist = float('inf')
        closest_color = 'unknown'
        
        # Separate colorful and neutral colors
        neutral_colors = {'black', 'white', 'gray', 'grey', 'silver', 'charcoal'}
        
        for color_name, color_rgb in self.color_names.items():
            # Convert reference color to LAB
            ref_rgb_normalized = color_rgb.astype(np.float32) / 255.0
            ref_rgb_reshaped = ref_rgb_normalized.reshape(1, 1, 3)
            lab_ref = rgb2lab(ref_rgb_reshaped)[0, 0]
            
            # Calculate Euclidean distance in LAB space
            dist = np.sqrt(np.sum((lab_input - lab_ref) ** 2))
            
            # If input is neutral, prefer neutral color names
            # If input is colorful, prefer colorful color names
            if is_neutral:
                if color_name in neutral_colors and dist < min_dist:
                    min_dist = dist
                    closest_color = color_name
            else:
                # For colorful inputs, avoid neutral colors unless very close
                if color_name not in neutral_colors:
                    if dist < min_dist:
                        min_dist = dist
                        closest_color = color_name
                elif dist < min_dist * 0.7:  # Only if much closer
                    min_dist = dist
                    closest_color = color_name
        
        # Fallback: if no good match found, use closest overall
        if closest_color == 'unknown':
            min_dist = float('inf')
            for color_name, color_rgb in self.color_names.items():
                ref_rgb_normalized = color_rgb.astype(np.float32) / 255.0
                ref_rgb_reshaped = ref_rgb_normalized.reshape(1, 1, 3)
                lab_ref = rgb2lab(ref_rgb_reshaped)[0, 0]
                dist = np.sqrt(np.sum((lab_input - lab_ref) ** 2))
                if dist < min_dist:
                    min_dist = dist
                    closest_color = color_name
        
        return closest_color

    def _init_color_names(self) -> Dict[str, np.ndarray]:
        """Initialize comprehensive color name to RGB mapping."""
        return {
            # Primary colors
            'red': np.array([220, 20, 60]),
            'orange': np.array([255, 140, 0]),
            'yellow': np.array([255, 215, 0]),
            'green': np.array([34, 139, 34]),
            'blue': np.array([30, 144, 255]),
            'indigo': np.array([75, 0, 130]),
            'violet': np.array([138, 43, 226]),
            
            # Secondary colors
            'pink': np.array([255, 192, 203]),
            'purple': np.array([128, 0, 128]),
            'cyan': np.array([0, 255, 255]),
            'magenta': np.array([255, 0, 255]),
            'lime': np.array([50, 205, 50]),
            'aqua': np.array([0, 255, 255]),
            
            # Neutrals
            'black': np.array([0, 0, 0]),
            'gray': np.array([128, 128, 128]),
            'grey': np.array([128, 128, 128]),
            'white': np.array([255, 255, 255]),
            'silver': np.array([192, 192, 192]),
            'charcoal': np.array([54, 69, 79]),
            
            # Browns and earth tones
            'brown': np.array([139, 69, 19]),
            'beige': np.array([245, 245, 220]),
            'tan': np.array([210, 180, 140]),
            'khaki': np.array([240, 230, 140]),
            'camel': np.array([193, 154, 107]),
            'chocolate': np.array([210, 105, 30]),
            'coffee': np.array([111, 78, 55]),
            
            # Blues
            'navy': np.array([0, 0, 128]),
            'royal blue': np.array([65, 105, 225]),
            'sky blue': np.array([135, 206, 235]),
            'turquoise': np.array([64, 224, 208]),
            'teal': np.array([0, 128, 128]),
            'steel blue': np.array([70, 130, 180]),
            
            # Reds and pinks
            'maroon': np.array([128, 0, 0]),
            'burgundy': np.array([128, 0, 32]),
            'crimson': np.array([220, 20, 60]),
            'coral': np.array([255, 127, 80]),
            'salmon': np.array([250, 128, 114]),
            'rose': np.array([255, 228, 225]),
            'cherry': np.array([222, 49, 99]),
            
            # Greens
            'olive': np.array([128, 128, 0]),
            'forest green': np.array([34, 139, 34]),
            'emerald': np.array([80, 200, 120]),
            'mint': np.array([189, 252, 201]),
            'sage': np.array([188, 184, 138]),
            
            # Yellows and oranges
            'gold': np.array([255, 215, 0]),
            'amber': np.array([255, 191, 0]),
            'peach': np.array([255, 218, 185]),
            'apricot': np.array([251, 206, 177]),
            
            # Purples and violets
            'lavender': np.array([230, 230, 250]),
            'plum': np.array([221, 160, 221]),
            'mauve': np.array([224, 176, 255]),
            'lilac': np.array([200, 162, 200]),
            
            # Whites and creams
            'cream': np.array([255, 253, 208]),
            'ivory': np.array([255, 255, 240]),
            'off-white': np.array([250, 250, 250]),
            'pearl': np.array([234, 224, 200]),
        }

    def get_color_embedding(self, color_name: str) -> np.ndarray:
        """
        Get CLIP embedding for a color description.
        Enables semantic matching (e.g., "red" matches "crimson", "scarlet", "burgundy").

        Args:
            color_name: Color description (e.g., "red", "navy blue", "charcoal gray")

        Returns:
            Normalized 512-dimensional embedding as numpy array

        Raises:
            ValueError: If color_name is empty or invalid
        """
        if not color_name or not isinstance(color_name, str):
            raise ValueError("color_name must be a non-empty string")
        
        if len(color_name.strip()) == 0:
            raise ValueError("color_name cannot be empty or whitespace only")

        # Load CLIP model for embeddings (lazy load)
        if not hasattr(self, '_clip_model'):
            try:
                print("Loading CLIP model for color embeddings...")
                self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_device = "cuda" if torch.cuda.is_available() else "cpu"
                if self._clip_device == "cuda":
                    self._clip_model = self._clip_model.to(self._clip_device)
                self._clip_model.eval()
                print(f"CLIP model loaded on {self._clip_device}")
            except Exception as e:
                raise RuntimeError(f"Failed to load CLIP model for color embeddings: {e}")

        try:
            # Create prompt for color
            prompt = f"a {color_name} colored object"
            
            # Process text with CLIP
            inputs = self._clip_processor(text=[prompt], return_tensors="pt", padding=True)
            inputs = {k: v.to(self._clip_device) for k, v in inputs.items()}

            with torch.no_grad():
                text_features = self._clip_model.get_text_features(**inputs)

            # Convert to numpy and normalize
            embedding = text_features.cpu().numpy().flatten()
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            raise ValueError(f"Failed to create color embedding for '{color_name}': {e}")


# Global instance
_color_detector = None

def get_color_embedding(color_name: str) -> np.ndarray:
    """
    Get CLIP embedding for a color description.
    Enables semantic matching for color queries.

    Args:
        color_name: Color description (e.g., "red", "navy blue", "charcoal")

    Returns:
        Normalized 512-dimensional embedding

    Example:
        emb = get_color_embedding("red")
        # Can match against "crimson", "scarlet", "burgundy", etc.
    """
    global _color_detector
    if _color_detector is None:
        _color_detector = ColorDetector()
    return _color_detector.get_color_embedding(color_name)


def get_color_embeddings(color_names: List[str]) -> np.ndarray:
    """
    Get CLIP embeddings for multiple color names (without garment info).
    Useful when you only have color names from detection.

    Args:
        color_names: List of color names (e.g., ['red', 'blue', 'black'])

    Returns:
        Array of shape (n_colors, 512) with normalized embeddings

    Example:
        # From detect_color result
        color_info = detect_color("crop.jpg")
        colors = [c['name'] for c in color_info['colors']]  # ['red', 'blue', 'black']
        embeddings = get_color_embeddings(colors)  # Returns: (3, 512) array
        
        # Or just from color names
        embeddings = get_color_embeddings(['red', 'blue'])
    """
    global _color_detector
    if _color_detector is None:
        _color_detector = ColorDetector()
    
    if not color_names:
        return np.array([]).reshape(0, 512)
    
    embeddings = []
    for color_name in color_names:
        emb = _color_detector.get_color_embedding(color_name)
        embeddings.append(emb)
    
    return np.array(embeddings)


def detect_color(image_path: str, n_colors: int = 3) -> Dict:
    """
    Detect dominant color(s) in a garment image.

    Args:
        image_path: Path to cropped garment image
        n_colors: Number of dominant colors to detect (default: 3)

    Returns:
        Dictionary with color information:
        {
            'primary_color': 'red',
            'primary_rgb': [255, 0, 0],
            'colors': [
                {'name': 'red', 'rgb': [255, 0, 0], 'percentage': 45.2},
                ...
            ]
        }

    Example:
        color_info = detect_color("garment_crops/image_dress_0.jpg")
        # Returns: {'primary_color': 'red', 'primary_rgb': [255, 0, 0], ...}
    """
    global _color_detector
    if _color_detector is None:
        _color_detector = ColorDetector()
    return _color_detector.detect_color(image_path, n_colors)
