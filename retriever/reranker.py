"""
Fashion Re-ranker

Multi-attribute re-ranking with weighted fusion of fashion, color, garment, scene, and style similarities.
"""

import numpy as np
from typing import List, Dict, Optional


class FashionReRanker:
    """Smart multi-attribute re-ranker with dynamic weighting based on query content."""

    def __init__(self,
                 base_fashion_weight: float = 0.30,
                 dynamic_weighting: bool = True):
        """
        Initialize smart re-ranker with dynamic weighting.

        Args:
            base_fashion_weight: Base weight for Fashion-CLIP (always present)
            dynamic_weighting: Whether to dynamically adjust weights based on query
        """
        # No base_fashion_weight since Fashion-CLIP is excluded from re-ranking
        self.dynamic_weighting = dynamic_weighting

        # Initialize with zero weights (will be set by dynamic weighting)
        self.weights = {
            'fashion': 0.0,  # No Fashion-CLIP in re-ranking
            'color': 0.0,
            'garment': 0.0,
            'color_garment_pairs': 0.0,
            'scene': 0.0,
            'style': 0.0
        }

        print(f"✅ Smart Re-ranker initialized:")
        print(f"   Dynamic weighting: ENABLED")
        print(f"   Fashion-CLIP: EXCLUDED from re-ranking (already used for initial retrieval)")

    def rerank(self, query: str, candidates: List[Dict], embeddings_cache: Optional[np.ndarray] = None, query_attributes: Optional[Dict] = None) -> List[Dict]:
        """
        Re-rank candidates using weighted multi-attribute similarity fusion.

        Args:
            query: Search query for attribute extraction
            candidates: Candidate results from initial retrieval
            embeddings_cache: Optional embeddings for scene/style similarity
            query_attributes: Pre-processed query attributes (if available)

        Returns:
            Re-ranked candidates sorted by final score
        """
        if not candidates:
            return candidates

        # Cache embeddings for scene/style similarity computation
        if embeddings_cache is not None:
            self._embeddings_cache = embeddings_cache

        # Pre-compute query embeddings for efficiency
        query_embeddings = self._get_query_embeddings(query)

        # Use provided query attributes or extract them
        if query_attributes:
            query_attrs = query_attributes
        else:
            query_attrs = self._extract_query_attributes(query)

        # Calculate dynamic weights based on query content
        if self.dynamic_weighting:
            dynamic_weights = self._calculate_dynamic_weights(query_attrs, query_embeddings)
            # Override static weights with dynamic ones
            original_weights = self.weights.copy()
            self.weights = dynamic_weights

        reranked_candidates = []

        for candidate in candidates:
            # Start with zero scores (no Fashion-CLIP in re-ranking)
            scores = {
                'fashion': 0.0,  # Not used in re-ranking
                'color': 0.0,
                'garment': 0.0,
                'color_garment_pairs': 0.0,
                'scene': 0.0,
                'style': 0.0
            }

            # Compute color-garment pair similarity (highest priority)
            if self.weights.get('color_garment_pairs', 0) > 0:
                scores['color_garment_pairs'] = self._compute_color_garment_pair_similarity(
                    query_attrs.get('color_garment_pairs', []),
                    candidate
                )

            # Compute individual attribute similarities
            scores['color'] = self._compute_color_similarity(
                query_attrs['colors'],
                candidate
            )
            scores['garment'] = self._compute_garment_similarity(
                query_attrs['garments'],
                candidate
            )
            scores['scene'] = self._compute_scene_similarity(
                query_embeddings['scene'],
                candidate
            )

            if self.weights['style'] > 0:
                scores['style'] = self._compute_style_similarity(
                    query_embeddings['style'],
                    candidate
                )

            # Compute weighted final score
            final_score = sum(
                scores[attr] * weight 
                for attr, weight in self.weights.items()
            )

            # Create re-ranked result
            reranked_result = candidate.copy()
            reranked_result['rerank_score'] = float(final_score)
            reranked_result['attribute_scores'] = scores
            reranked_result['weights'] = self.weights.copy()
            reranked_result['query_attributes'] = query_attrs  # For debugging

            reranked_candidates.append(reranked_result)

        # Restore original weights if they were dynamically changed
        if self.dynamic_weighting:
            self.weights = original_weights

        # Sort by re-ranked score (descending)
        reranked_candidates.sort(key=lambda x: x['rerank_score'], reverse=True)

        return reranked_candidates

    def _get_query_embeddings(self, query: str) -> Dict[str, np.ndarray]:
        """Get embeddings for different attributes from the query."""
        from indexer.attributes import match_style_query, match_scene_query
        
        return {
            'style': match_style_query(query),
            'scene': match_scene_query(query)
        }

    def _extract_query_attributes(self, query: str) -> Dict[str, List[str]]:
        """
        Extract structured attributes from query.
        
        This is a SIMPLE version. For production, use LLM parser!
        """
        query_lower = query.lower()
        
        # Expanded color vocabulary with synonyms and modifiers
        color_map = {
            'red': ['red', 'crimson', 'scarlet', 'burgundy', 'maroon', 'cherry', 'ruby'],
            'blue': ['blue', 'navy', 'azure', 'cobalt', 'teal', 'sapphire', 'steel blue'],
            'green': ['green', 'olive', 'emerald', 'lime', 'sage', 'mint'],
            'yellow': ['yellow', 'golden', 'lemon', 'amber', 'bright yellow', 'sunny', 'canary'],
            'black': ['black', 'charcoal', 'ebony', 'jet'],
            'white': ['white', 'ivory', 'cream', 'pearl', 'snow'],
            'gray': ['gray', 'grey', 'silver', 'slate', 'ash'],
            'brown': ['brown', 'tan', 'beige', 'khaki', 'coffee', 'chocolate', 'camel'],
            'pink': ['pink', 'rose', 'coral', 'salmon', 'blush'],
            'purple': ['purple', 'violet', 'lavender', 'plum', 'mauve'],
            'orange': ['orange', 'rust', 'copper', 'peach', 'apricot']
        }
        
        # Garment vocabulary with variations
        garment_map = {
            'shirt': ['shirt', 't-shirt', 'tshirt', 'top', 'blouse'],
            'dress': ['dress', 'gown', 'frock'],
            'pants': ['pants', 'trousers', 'jeans', 'slacks'],
            'jacket': ['jacket', 'blazer', 'coat', 'cardigan'],
            'skirt': ['skirt'],
            'shorts': ['shorts'],
            'sweater': ['sweater', 'pullover', 'jumper'],
            'hoodie': ['hoodie', 'sweatshirt'],
            'tie': ['tie', 'necktie', 'bow tie'],
            'scarf': ['scarf'],
            'hat': ['hat', 'cap', 'beanie'],
            'shoes': ['shoes', 'sneakers', 'boots', 'sandals', 'heels'],
            'coat': ['coat', 'raincoat', 'overcoat', 'parka', 'rain coat']  # Added rain coat variation
        }
        
        # Extract colors (handle modifiers like "bright yellow")
        found_colors = []
        for base_color, synonyms in color_map.items():
            # Check for exact matches first
            for syn in synonyms:
                if syn in query_lower:
                    found_colors.append(base_color)
                    break
            # Also check for base color with modifiers (e.g., "bright yellow" -> "yellow")
            if base_color in query_lower:
                found_colors.append(base_color)
        
        # Remove duplicates while preserving order
        found_colors = list(dict.fromkeys(found_colors))
        
        # Extract garments
        found_garments = []
        for base_garment, variations in garment_map.items():
            if any(var in query_lower for var in variations):
                found_garments.append(base_garment)
        
        return {
            'colors': found_colors,
            'garments': found_garments
        }

    def _compute_color_similarity(
        self, 
        query_colors: List[str], 
        candidate: Dict
    ) -> float:
        """
        Compute color similarity with FIXED metadata extraction.
        
        Args:
            query_colors: Colors extracted from query
            candidate: Candidate result with metadata
            
        Returns:
            Score between 0 and 1
        """
        if not query_colors:
            return 0.5  # Neutral score when no colors in query
        
        # Extract colors from structured metadata
        metadata = candidate.get('metadata', {})
        
        # Try garments_with_colors first (structured format)
        garment_items = metadata.get('garments_with_colors', [])
        
        # Collect all detected colors
        detected_colors = []
        
        # If we have structured garment items with colors
        if garment_items and isinstance(garment_items[0] if garment_items else None, dict):
            for item in garment_items:
                # Add primary color
                primary = item.get('primary_color', '').lower()
                if primary and primary != 'unknown':
                    detected_colors.append(primary)
                
                # Add all colors
                for color_info in item.get('colors', []):
                    if isinstance(color_info, dict):
                        color_name = color_info.get('name', '').lower()
                        if color_name:
                            detected_colors.append(color_name)
        
        # Fallback: try all_colors list (simple format)
        if not detected_colors:
            all_colors = metadata.get('all_colors', [])
            detected_colors = [c.lower() for c in all_colors if isinstance(c, str)]
        
        if not detected_colors:
            return 0.0  # No colors detected - strong penalty for no color match
        
        # Normalize query colors to lowercase
        query_colors_lower = [c.lower() for c in query_colors]
        detected_colors_lower = [c.lower() for c in detected_colors]
        
        # Compute matches with better matching logic
        matches = 0
        for query_color in query_colors_lower:
            # Check for exact or partial matches
            matched = False
            for detected_color in detected_colors_lower:
                # Exact match
                if query_color == detected_color:
                    matches += 1
                    matched = True
                    break
                # Partial match (e.g., "red" matches "crimson red")
                elif query_color in detected_color or detected_color in query_color:
                    matches += 0.8  # Slightly lower score for partial match
                    matched = True
                    break
            
            # If no match found, check for color synonyms
            if not matched:
                # Check for color family matches (e.g., red/crimson/maroon)
                color_families = {
                    'red': ['crimson', 'maroon', 'burgundy', 'coral', 'rose', 'cherry', 'salmon'],
                    'blue': ['navy', 'royal blue', 'sky blue', 'turquoise', 'teal', 'steel blue'],
                    'green': ['olive', 'forest green', 'emerald', 'mint', 'sage'],
                    'yellow': ['gold', 'amber'],
                    'purple': ['violet', 'lavender', 'plum', 'mauve', 'lilac'],
                    'orange': ['coral', 'peach', 'apricot'],
                    'pink': ['rose', 'coral', 'salmon'],
                    'brown': ['tan', 'khaki', 'camel', 'chocolate', 'coffee'],
                }
                
                for family, synonyms in color_families.items():
                    if query_color == family or query_color in synonyms:
                        # Check if any detected color is in the same family
                        for detected_color in detected_colors_lower:
                            if detected_color == family or detected_color in synonyms:
                                matches += 0.6  # Lower score for family match
                                matched = True
                                break
                        if matched:
                            break
        
        # Calculate similarity score
        if len(query_colors_lower) > 0:
            similarity = matches / len(query_colors_lower)
        else:
            similarity = 0.0
        
        # Apply penalty if query has colorful colors but candidate only has neutrals
        neutral_colors = {'white', 'gray', 'grey', 'black', 'silver', 'charcoal', 'off-white', 'ivory', 'cream', 'beige'}
        query_has_colorful = any(c not in neutral_colors for c in query_colors_lower)
        candidate_only_neutral = all(c in neutral_colors for c in detected_colors_lower) if detected_colors_lower else False
        
        if query_has_colorful and candidate_only_neutral and similarity < 0.5:
            # Strong penalty: query wants colorful but candidate is neutral
            similarity = similarity * 0.3  # Reduce score significantly
        
        return min(similarity, 1.0)  # Cap at 1.0
        return max(0.0, min(1.0, similarity))

    def _compute_garment_similarity(
        self, 
        query_garments: List[str], 
        candidate: Dict
    ) -> float:
        """
        Compute garment similarity with FIXED metadata extraction.
        
        Args:
            query_garments: Garments extracted from query
            candidate: Candidate result with metadata
            
        Returns:
            Score between 0 and 1
        """
        if not query_garments:
            return 0.5  # Neutral score when no garments in query
        
        # Extract garments from structured metadata
        metadata = candidate.get('metadata', {})
        
        # Try garments_with_colors first (structured format)
        garment_items = metadata.get('garments_with_colors', [])
        
        if garment_items and isinstance(garment_items[0] if garment_items else None, dict):
            # Structured format: list of dicts with 'garment' key
            detected_garments = [
                item.get('garment', '').lower() 
                for item in garment_items
                if isinstance(item, dict) and item.get('garment')
            ]
        else:
            # Fallback: simple list of garment names
            detected_garments = [
                g.lower() 
                for g in metadata.get('garments', [])
                if isinstance(g, str)
            ]
        
        if not detected_garments:
            return 0.0  # No garments detected
        
        # Compute matches
        matches = 0
        for query_garment in query_garments:
            # Check if query garment appears in any detected garment
            for detected_garment in detected_garments:
                if query_garment in detected_garment or detected_garment in query_garment:
                    matches += 1
                    break  # Count each query garment only once
        
        similarity = matches / len(query_garments)
        return max(0.0, min(1.0, similarity))

    def _compute_scene_similarity(
        self, 
        query_scene_emb: np.ndarray, 
        candidate: Dict
    ) -> float:
        """
        Compute scene similarity using embeddings.
        
        Uses scene embeddings from metadata if available, otherwise extracts from unified embedding.
        """
        try:
            # Try to get scene embedding from metadata first
            metadata = candidate.get('metadata', {})
            if 'scene_embedding' in metadata:
                scene_emb = np.array(metadata['scene_embedding'], dtype=np.float32)
                if scene_emb.shape[0] == query_scene_emb.shape[0]:
                    # Compute cosine similarity
                    similarity = np.dot(query_scene_emb, scene_emb) / (
                        np.linalg.norm(query_scene_emb) * np.linalg.norm(scene_emb)
                    )
                    return float(max(0.0, min(1.0, similarity)))
            
            # Fallback: extract from unified embedding if available
            candidate_idx = candidate.get('index', -1)
            if candidate_idx != -1 and hasattr(self, '_embeddings_cache'):
                # Scene embedding is at positions 1024:1536 in unified embedding
                unified_emb = self._embeddings_cache[candidate_idx]
                if unified_emb.shape[0] >= 1536:
                    scene_emb = unified_emb[1024:1536]
                    similarity = np.dot(query_scene_emb, scene_emb) / (
                        np.linalg.norm(query_scene_emb) * np.linalg.norm(scene_emb)
                    )
                    return float(max(0.0, min(1.0, similarity)))
            
            # Default neutral score if no embedding available
            return 0.5
            
        except Exception as e:
            return 0.5

    def _compute_style_similarity(
        self, 
        query_style_emb: np.ndarray, 
        candidate: Dict
    ) -> float:
        """
        Compute style similarity using embeddings.
        
        Uses style embeddings from metadata if available, otherwise extracts from unified embedding.
        """
        try:
            # Try to get style embedding from metadata first
            metadata = candidate.get('metadata', {})
            if 'style_embedding' in metadata:
                style_emb = np.array(metadata['style_embedding'], dtype=np.float32)
                if style_emb.shape[0] == query_style_emb.shape[0]:
                    # Compute cosine similarity
                    similarity = np.dot(query_style_emb, style_emb) / (
                        np.linalg.norm(query_style_emb) * np.linalg.norm(style_emb)
                    )
                    return float(max(0.0, min(1.0, similarity)))
            
            # Fallback: extract from unified embedding if available
            candidate_idx = candidate.get('index', -1)
            if candidate_idx != -1 and hasattr(self, '_embeddings_cache'):
                # Style embedding is at positions 512:1024 in unified embedding
                unified_emb = self._embeddings_cache[candidate_idx]
                if unified_emb.shape[0] >= 1024:
                    style_emb = unified_emb[512:1024]
                    similarity = np.dot(query_style_emb, style_emb) / (
                        np.linalg.norm(query_style_emb) * np.linalg.norm(style_emb)
                    )
                    return float(max(0.0, min(1.0, similarity)))
            
            # Default neutral score if no embedding available
            return 0.5
            
        except Exception as e:
            return 0.5

    def _compute_color_garment_pair_similarity(
        self,
        query_pairs: List[Dict[str, str]],
        candidate: Dict
    ) -> float:
        """
        Compute color-garment pair similarity with HIGHEST priority.

        This checks for exact matches like "red dress" where both color and garment match.
        Much more specific than individual color/garment matching.

        Args:
            query_pairs: List of {'color': str, 'garment': str, 'phrase': str}
            candidate: Candidate result with metadata

        Returns:
            Score between 0 and 1 (1.0 = perfect match for all pairs)
        """
        if not query_pairs:
            return 0.0

        # Extract candidate garments with colors
        metadata = candidate.get('metadata', {})
        candidate_garments_colors = metadata.get('garments_with_colors', [])

        if not candidate_garments_colors:
            return 0.0

        # Check each query pair against candidate garments
        matches = 0
        total_pairs = len(query_pairs)

        for query_pair in query_pairs:
            query_color = query_pair['color']
            query_garment = query_pair['garment']

            # Look for exact color-garment match in candidate
            pair_matched = False
            for candidate_item in candidate_garments_colors:
                candidate_garment = candidate_item.get('garment', '').lower()
                candidate_colors = []

                # Get primary color
                primary_color = candidate_item.get('primary_color', '').lower()
                if primary_color and primary_color != 'unknown':
                    candidate_colors.append(primary_color)

                # Get all colors from the colors list
                for color_info in candidate_item.get('colors', []):
                    if isinstance(color_info, dict):
                        color_name = color_info.get('name', '').lower()
                        if color_name:
                            candidate_colors.append(color_name)

                # Check if this candidate garment matches the query garment
                garment_match = False
                for garment_synonym in [query_garment, f"{query_garment}s"]:  # Handle plural
                    if garment_synonym in candidate_garment or candidate_garment in garment_synonym:
                        garment_match = True
                        break

                # Check if any candidate color matches the query color
                color_match = False
                if garment_match:
                    for candidate_color in candidate_colors:
                        if query_color in candidate_color or candidate_color in query_color:
                            color_match = True
                            break

                if garment_match and color_match:
                    pair_matched = True
                    break

            if pair_matched:
                matches += 1

        # Return match ratio (perfect score if all pairs match)
        similarity = matches / total_pairs if total_pairs > 0 else 0.0
        return max(0.0, min(1.0, similarity))

    def _calculate_dynamic_weights(self, query_attrs: Dict, query_embeddings: Dict) -> Dict[str, float]:
        """
        Calculate dynamic weights based on query content.

        Smart weighting strategy:
        - Color-garment PAIRS get highest priority (if present)
        - Individual colors/garments get secondary priority
        - Scene/style get contextual weights
        - Fashion-CLIP always gets base weight

        Args:
            query_attrs: Extracted query attributes (colors, garments, etc.)
            query_embeddings: Query embeddings for scene/style

        Returns:
            Dict of normalized weights summing to 1.0
        """
        weights = {}

        # No base Fashion-CLIP weight - initial retrieval already filtered by Fashion-CLIP
        weights['fashion'] = 0.0

        # All weight (1.0) goes to dynamic attributes based on query content
        remaining_weight = 1.0

        # Priority 1: Color-Garment PAIRS (highest priority if present)
        has_color_garment_pairs = len(query_attrs.get('color_garment_pairs', [])) > 0
        has_individual_colors = len(query_attrs.get('colors', [])) > 0
        has_individual_garments = len(query_attrs.get('garments', [])) > 0
        has_scenes = len(query_attrs.get('scenes', [])) > 0
        has_styles = len(query_attrs.get('styles', [])) > 0

        active_attributes = []

        if has_color_garment_pairs:
            # If we have specific pairs like "blue tie", prioritize them heavily
            active_attributes.append(('color_garment_pairs', 0.40))
            # Still give some weight to individual matching as backup
            if has_individual_colors:
                active_attributes.append(('color', 0.10))
            if has_individual_garments:
                active_attributes.append(('garment', 0.10))
        else:
            # No pairs found - use smart hierarchy
            if has_individual_garments and has_individual_colors:
                # Both garments and colors present (like "blue tie")
                # PRIORITY: Garments first (0.35), then colors (0.25)
                active_attributes.append(('garment', 0.35))  # Higher priority for garments
                active_attributes.append(('color', 0.25))    # Secondary priority for colors
            elif has_individual_garments:
                # Only garments (like "tie") - show garments primarily
                active_attributes.append(('garment', 0.50))  # High priority for garment matching
            elif has_individual_colors:
                # Only colors (like "blue") - show color matching
                active_attributes.append(('color', 0.50))    # High priority for color matching

        # Contextual attributes (scene and style)
        if has_scenes:
            active_attributes.append(('scene', 0.15))
        if has_styles:
            active_attributes.append(('style', 0.15))

        # If no specific attributes found, distribute remaining weight to scene/style
        if not active_attributes:
            # Query might be general like "fashion" or "outfit" - focus on style/scene
            active_attributes = [('scene', 0.20), ('style', 0.20)]

        # Normalize weights to sum to remaining_weight
        total_active_weight = sum(weight for _, weight in active_attributes)
        if total_active_weight > 0:
            scale_factor = remaining_weight / total_active_weight
            for attr, weight in active_attributes:
                weights[attr] = weight * scale_factor
        else:
            # Fallback: distribute evenly
            weights['color'] = remaining_weight * 0.2
            weights['garment'] = remaining_weight * 0.2
            weights['scene'] = remaining_weight * 0.3
            weights['style'] = remaining_weight * 0.3

        # Ensure all weights are set
        for attr in ['color', 'garment', 'scene', 'style']:
            if attr not in weights:
                weights[attr] = 0.0

        # Debug logging
        print(f"🔄 Dynamic weights for query: {weights}")

        return weights

    def get_weights(self) -> Dict[str, float]:
        """Get current scoring weights."""
        return self.weights.copy()

    def set_weights(self, **weights):
        """Update scoring weights."""
        valid_keys = {'fashion', 'color', 'garment', 'scene', 'style'}
        for key, value in weights.items():
            if key not in valid_keys:
                raise ValueError(f"Invalid weight key: {key}")
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"Weight {key} must be between 0.0 and 1.0, got {value}")

        self.weights.update(weights)

        # Re-normalize weights to sum to 1.0
        total = sum(self.weights.values())
        if total > 0:
            for key in self.weights:
                self.weights[key] /= total

        print(f"✅ Updated weights: {self.weights}")


# Global instance
_reranker = None

def get_reranker(**weights) -> FashionReRanker:
    """Get global re-ranker instance (singleton pattern)."""
    global _reranker
    if _reranker is None:
        _reranker = FashionReRanker(**weights)
    return _reranker

def rerank_results(query: str, candidates: List[Dict], **weights) -> List[Dict]:
    """
    Convenience function for re-ranking search results.

    Args:
        query: Original search query
        candidates: List of candidate results from initial retrieval
        **weights: Optional weight overrides

    Returns:
        Re-ranked list of candidates
    """
    reranker = get_reranker()
    if weights:
        reranker.set_weights(**weights)
    return reranker.rerank(query, candidates)