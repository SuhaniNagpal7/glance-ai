"""
Negative Attribute Filter

Threshold-based filtering to exclude unwanted attributes from search results.
Applies negative filters before re-ranking to improve efficiency.
"""

import numpy as np
from typing import List, Dict, Optional, Set
from .query_processor import QueryAttributes


class NegativeFilter:
    """Filters candidates based on excluded attributes using configurable thresholds."""

    def __init__(self,
                 garment_threshold: float = 0.5,
                 color_threshold: float = 0.65,
                 scene_threshold: float = 0.7,
                 style_threshold: float = 0.7,
                 color_garment_pair_threshold: float = 0.6):
        """
        Initialize negative filter with attribute-specific thresholds.

        Args:
            garment_threshold: Minimum similarity to exclude garment (0.0-1.0)
                              Lower = more strict (excludes more)
            color_threshold: Minimum similarity to exclude color (0.0-1.0)
            scene_threshold: Minimum similarity to exclude scene (0.0-1.0)
            style_threshold: Minimum similarity to exclude style (0.0-1.0)
            color_garment_pair_threshold: Minimum similarity to exclude color-garment pair
        """
        self.garment_threshold = garment_threshold
        self.color_threshold = color_threshold
        self.scene_threshold = scene_threshold
        self.style_threshold = style_threshold
        self.color_garment_pair_threshold = color_garment_pair_threshold

    def filter_candidates(self,
                          candidates: List[Dict],
                          excluded_attributes: Dict[str, List],
                          embeddings_cache: Optional[np.ndarray] = None,
                          verbose: bool = False) -> List[Dict]:
        """
        Filter out candidates that match excluded attributes.

        Args:
            candidates: List of candidate results from initial retrieval
            excluded_attributes: Dict with excluded_colors, excluded_garments, etc.
            embeddings_cache: Optional unified embeddings for scene/style similarity
            verbose: Enable debug logging

        Returns:
            Filtered list of candidates (excluded items removed)
        """
        if not candidates:
            return candidates

        if not excluded_attributes or not any(excluded_attributes.values()):
            # No exclusions, return all candidates
            return candidates

        # Cache embeddings for scene/style similarity
        if embeddings_cache is not None:
            self._embeddings_cache = embeddings_cache

        filtered_candidates = []
        excluded_count = 0

        for candidate in candidates:
            should_exclude = False
            exclusion_reason = None

            # Check color-garment pairs first (most specific)
            if excluded_attributes.get('excluded_color_garment_pairs'):
                if self._matches_excluded_color_garment_pairs(
                    candidate, excluded_attributes['excluded_color_garment_pairs']
                ):
                    should_exclude = True
                    exclusion_reason = "matches excluded color-garment pair"

            # Check individual attributes (only if not already excluded)
            if not should_exclude and excluded_attributes.get('excluded_garments'):
                if self._matches_excluded_garments(
                    candidate, excluded_attributes['excluded_garments']
                ):
                    should_exclude = True
                    exclusion_reason = "contains excluded garment"

            if not should_exclude and excluded_attributes.get('excluded_colors'):
                if self._matches_excluded_colors(
                    candidate, excluded_attributes['excluded_colors']
                ):
                    should_exclude = True
                    exclusion_reason = "contains excluded color"
                    if verbose:
                        # Debug: show what colors were detected
                        metadata = candidate.get('metadata', {})
                        detected_colors = []
                        garment_items = metadata.get('garments_with_colors', [])
                        if garment_items:
                            for item in garment_items:
                                primary = item.get('primary_color', '').lower()
                                if primary and primary != 'unknown':
                                    detected_colors.append(primary)
                                for color_info in item.get('colors', []):
                                    if isinstance(color_info, dict):
                                        color_name = color_info.get('name', '').lower()
                                        if color_name:
                                            detected_colors.append(color_name)
                        if not detected_colors:
                            all_colors = metadata.get('all_colors', [])
                            detected_colors = [c.lower() for c in all_colors if isinstance(c, str)]
                        print(f"      🚫 Excluding: {candidate.get('image_key', 'unknown')} - detected colors: {detected_colors}, excluded: {excluded_attributes['excluded_colors']}")

            if not should_exclude and excluded_attributes.get('excluded_scenes'):
                if self._matches_excluded_scenes(
                    candidate, excluded_attributes['excluded_scenes']
                ):
                    should_exclude = True
                    exclusion_reason = "matches excluded scene"

            if not should_exclude and excluded_attributes.get('excluded_styles'):
                if self._matches_excluded_styles(
                    candidate, excluded_attributes['excluded_styles']
                ):
                    should_exclude = True
                    exclusion_reason = "matches excluded style"

            # Only include if not excluded
            if not should_exclude:
                filtered_candidates.append(candidate)
            else:
                excluded_count += 1
                if verbose and exclusion_reason:
                    print(f"      🚫 Excluded: {candidate.get('image_key', 'unknown')} - {exclusion_reason}")

        if verbose and excluded_count > 0:
            print(f"      Total excluded: {excluded_count} candidates")

        return filtered_candidates

    def _matches_excluded_garments(self, candidate: Dict, excluded_garments: List[str]) -> bool:
        """
        Check if candidate matches any excluded garment.

        Args:
            candidate: Candidate result with metadata
            excluded_garments: List of excluded garment names

        Returns:
            True if candidate should be excluded
        """
        if not excluded_garments:
            return False

        metadata = candidate.get('metadata', {})
        excluded_garments_lower = [g.lower() for g in excluded_garments]

        # Try garments_with_colors first (structured format)
        garment_items = metadata.get('garments_with_colors', [])
        
        if garment_items and isinstance(garment_items[0] if garment_items else None, dict):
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
            return False

        # Check for matches (exact or partial)
        for excluded_garment in excluded_garments_lower:
            for detected_garment in detected_garments:
                # Exact match
                if excluded_garment == detected_garment:
                    return True
                # Partial match (e.g., "tie" matches "necktie")
                if excluded_garment in detected_garment or detected_garment in excluded_garment:
                    return True

        return False

    def _matches_excluded_colors(self, candidate: Dict, excluded_colors: List[str]) -> bool:
        """
        Check if candidate matches any excluded color.

        Args:
            candidate: Candidate result with metadata
            excluded_colors: List of excluded color names

        Returns:
            True if candidate should be excluded
        """
        if not excluded_colors:
            return False

        metadata = candidate.get('metadata', {})
        excluded_colors_lower = [c.lower() for c in excluded_colors]

        # Collect all detected colors
        detected_colors = []

        # Try garments_with_colors first (structured format)
        garment_items = metadata.get('garments_with_colors', [])
        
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
        
        # Also check all_colors list (even if we found colors in garments_with_colors)
        # This ensures we catch all colors - check this FIRST as it's more comprehensive
        all_colors = metadata.get('all_colors', [])
        if all_colors:
            # Use all_colors as primary source, it's more complete
            detected_colors = [c.lower() for c in all_colors if isinstance(c, str)]
            # Also add colors from garments_with_colors if not already present
            if garment_items and isinstance(garment_items[0] if garment_items else None, dict):
                for item in garment_items:
                    primary = item.get('primary_color', '').lower()
                    if primary and primary != 'unknown' and primary not in detected_colors:
                        detected_colors.append(primary)
                    for color_info in item.get('colors', []):
                        if isinstance(color_info, dict):
                            color_name = color_info.get('name', '').lower()
                            if color_name and color_name not in detected_colors:
                                detected_colors.append(color_name)
        else:
            # Fallback: only use garments_with_colors if all_colors is empty
            pass  # detected_colors already populated from garments_with_colors above

        if not detected_colors:
            return False

        # Check for matches with color family matching
        color_families = {
            'red': ['crimson', 'maroon', 'burgundy', 'coral', 'rose', 'cherry', 'salmon', 'scarlet'],
            'blue': ['navy', 'royal blue', 'sky blue', 'turquoise', 'teal', 'steel blue', 'azure', 'cobalt'],
            'green': ['olive', 'forest green', 'emerald', 'mint', 'sage', 'lime'],
            'yellow': ['gold', 'amber', 'golden', 'lemon', 'canary'],
            'purple': ['violet', 'lavender', 'plum', 'mauve', 'lilac', 'eggplant'],
            'orange': ['coral', 'peach', 'apricot', 'rust', 'copper', 'tangerine'],
            'pink': ['rose', 'coral', 'salmon', 'blush', 'fuchsia', 'hot pink'],
            'brown': ['tan', 'khaki', 'camel', 'chocolate', 'coffee', 'taupe', 'beige'],
            'black': ['charcoal', 'ebony', 'jet', 'midnight'],
            'white': ['ivory', 'cream', 'pearl', 'snow', 'off-white'],
            'gray': ['grey', 'silver', 'slate', 'ash', 'graphite']
        }

        for excluded_color in excluded_colors_lower:
            # First, determine which family the excluded color belongs to
            excluded_family = None
            excluded_synonyms = []
            for family, synonyms in color_families.items():
                if excluded_color == family or excluded_color in synonyms:
                    excluded_family = family
                    excluded_synonyms = synonyms
                    break
            
            for detected_color in detected_colors:
                # Exact match
                if excluded_color == detected_color:
                    return True
                
                # Partial match (e.g., "white" matches "off-white", "ivory" matches "ivory white")
                if excluded_color in detected_color or detected_color in excluded_color:
                    return True
                
                # Color family match - check if detected color is in the same family
                if excluded_family:
                    # Check if detected color is the base family color
                    if detected_color == excluded_family:
                        return True
                    # Check if detected color is in the excluded color's family synonyms
                    if detected_color in excluded_synonyms:
                        return True
                    # Also check reverse: if detected color's family matches excluded family
                    detected_family = None
                    for family, synonyms in color_families.items():
                        if detected_color == family or detected_color in synonyms:
                            detected_family = family
                            break
                    if detected_family == excluded_family:
                        return True
                else:
                    # If excluded color doesn't have a family, check if detected color has a family that matches
                    detected_family = None
                    for family, synonyms in color_families.items():
                        if detected_color == family or detected_color in synonyms:
                            detected_family = family
                            break
                    # If both are base colors without families, they should match if equal (already checked above)
                    if detected_family and excluded_color == detected_family:
                        return True

        return False

    def _matches_excluded_scenes(self, candidate: Dict, excluded_scenes: List[str]) -> bool:
        """
        Check if candidate matches any excluded scene using embeddings.

        Args:
            candidate: Candidate result with metadata
            excluded_scenes: List of excluded scene names

        Returns:
            True if candidate should be excluded
        """
        if not excluded_scenes:
            return False

        try:
            from indexer.attributes import match_scene_query
            
            # Get scene embeddings for excluded scenes
            excluded_embeddings = []
            for scene in excluded_scenes:
                scene_emb = match_scene_query(scene)
                excluded_embeddings.append(scene_emb)

            # Get candidate scene embedding
            metadata = candidate.get('metadata', {})
            
            # Try to get from metadata first
            if 'scene_embedding' in metadata:
                candidate_emb = np.array(metadata['scene_embedding'], dtype=np.float32)
            else:
                # Fallback: extract from unified embedding
                candidate_idx = candidate.get('index', -1)
                if candidate_idx != -1 and hasattr(self, '_embeddings_cache'):
                    unified_emb = self._embeddings_cache[candidate_idx]
                    if unified_emb.shape[0] >= 1536:
                        candidate_emb = unified_emb[1024:1536]  # Scene embedding position
                    else:
                        return False
                else:
                    return False

            # Check similarity with each excluded scene
            for excluded_emb in excluded_embeddings:
                similarity = np.dot(candidate_emb, excluded_emb) / (
                    np.linalg.norm(candidate_emb) * np.linalg.norm(excluded_emb)
                )
                if similarity >= self.scene_threshold:
                    return True

            return False

        except Exception as e:
            # If embedding comparison fails, fall back to simple string matching
            metadata = candidate.get('metadata', {})
            # No direct scene string in metadata, so return False (conservative)
            return False

    def _matches_excluded_styles(self, candidate: Dict, excluded_styles: List[str]) -> bool:
        """
        Check if candidate matches any excluded style using embeddings.

        Args:
            candidate: Candidate result with metadata
            excluded_styles: List of excluded style names

        Returns:
            True if candidate should be excluded
        """
        if not excluded_styles:
            return False

        try:
            from indexer.attributes import match_style_query
            
            # Get style embeddings for excluded styles
            excluded_embeddings = []
            for style in excluded_styles:
                style_emb = match_style_query(style)
                excluded_embeddings.append(style_emb)

            # Get candidate style embedding
            metadata = candidate.get('metadata', {})
            
            # Try to get from metadata first
            if 'style_embedding' in metadata:
                candidate_emb = np.array(metadata['style_embedding'], dtype=np.float32)
            else:
                # Fallback: extract from unified embedding
                candidate_idx = candidate.get('index', -1)
                if candidate_idx != -1 and hasattr(self, '_embeddings_cache'):
                    unified_emb = self._embeddings_cache[candidate_idx]
                    if unified_emb.shape[0] >= 1024:
                        candidate_emb = unified_emb[512:1024]  # Style embedding position
                    else:
                        return False
                else:
                    return False

            # Check similarity with each excluded style
            for excluded_emb in excluded_embeddings:
                similarity = np.dot(candidate_emb, excluded_emb) / (
                    np.linalg.norm(candidate_emb) * np.linalg.norm(excluded_emb)
                )
                if similarity >= self.style_threshold:
                    return True

            return False

        except Exception as e:
            # If embedding comparison fails, return False (conservative)
            return False

    def _matches_excluded_color_garment_pairs(self, candidate: Dict, excluded_pairs: List[Dict[str, str]]) -> bool:
        """
        Check if candidate matches any excluded color-garment pair.

        Args:
            candidate: Candidate result with metadata
            excluded_pairs: List of {'color': str, 'garment': str} dicts

        Returns:
            True if candidate should be excluded
        """
        if not excluded_pairs:
            return False

        metadata = candidate.get('metadata', {})
        candidate_garments_colors = metadata.get('garments_with_colors', [])

        if not candidate_garments_colors:
            return False

        # Check each excluded pair against candidate garments
        for excluded_pair in excluded_pairs:
            excluded_color = excluded_pair['color'].lower()
            excluded_garment = excluded_pair['garment'].lower()

            for candidate_item in candidate_garments_colors:
                candidate_garment = candidate_item.get('garment', '').lower()
                candidate_colors = []

                # Get primary color
                primary_color = candidate_item.get('primary_color', '').lower()
                if primary_color and primary_color != 'unknown':
                    candidate_colors.append(primary_color)

                # Get all colors
                for color_info in candidate_item.get('colors', []):
                    if isinstance(color_info, dict):
                        color_name = color_info.get('name', '').lower()
                        if color_name:
                            candidate_colors.append(color_name)

                # Check garment match
                garment_match = False
                for garment_synonym in [excluded_garment, f"{excluded_garment}s"]:
                    if garment_synonym in candidate_garment or candidate_garment in garment_synonym:
                        garment_match = True
                        break

                # Check color match
                color_match = False
                if garment_match:
                    for candidate_color in candidate_colors:
                        if excluded_color in candidate_color or candidate_color in excluded_color:
                            color_match = True
                            break

                # If both match, exclude this candidate
                if garment_match and color_match:
                    return True

        return False

    def filter_with_relaxed_thresholds(self,
                                       candidates: List[Dict],
                                       excluded_attributes: Dict[str, List],
                                       embeddings_cache: Optional[np.ndarray] = None,
                                       relaxation_factor: float = 0.1) -> List[Dict]:
        """
        Filter candidates with gradually relaxed thresholds if too many are excluded.

        Args:
            candidates: List of candidate results
            excluded_attributes: Dict with excluded attributes
            embeddings_cache: Optional embeddings cache
            relaxation_factor: How much to relax thresholds (0.1 = 10% increase)

        Returns:
            Filtered candidates (may be more lenient if initial filtering too strict)
        """
        # Try with original thresholds first
        filtered = self.filter_candidates(candidates, excluded_attributes, embeddings_cache)
        
        # If too many filtered out, relax thresholds
        if len(filtered) < len(candidates) * 0.1:  # Less than 10% remain
            # Temporarily relax thresholds
            original_thresholds = {
                'garment': self.garment_threshold,
                'color': self.color_threshold,
                'scene': self.scene_threshold,
                'style': self.style_threshold
            }
            
            # Relax by increasing thresholds (makes filtering less strict)
            self.garment_threshold = min(1.0, self.garment_threshold + relaxation_factor)
            self.color_threshold = min(1.0, self.color_threshold + relaxation_factor)
            self.scene_threshold = min(1.0, self.scene_threshold + relaxation_factor)
            self.style_threshold = min(1.0, self.style_threshold + relaxation_factor)
            
            # Re-filter
            filtered = self.filter_candidates(candidates, excluded_attributes, embeddings_cache)
            
            # Restore original thresholds
            self.garment_threshold = original_thresholds['garment']
            self.color_threshold = original_thresholds['color']
            self.scene_threshold = original_thresholds['scene']
            self.style_threshold = original_thresholds['style']
        
        return filtered


# Global instance
_filter = None

def get_negative_filter(**kwargs) -> NegativeFilter:
    """Get global negative filter instance (singleton pattern)."""
    global _filter
    if _filter is None:
        _filter = NegativeFilter(**kwargs)
    return _filter

def filter_candidates(candidates: List[Dict], 
                     excluded_attributes: Dict[str, List],
                     embeddings_cache: Optional[np.ndarray] = None) -> List[Dict]:
    """
    Convenience function for filtering candidates.

    Args:
        candidates: List of candidate results
        excluded_attributes: Dict with excluded attributes
        embeddings_cache: Optional embeddings cache

    Returns:
        Filtered candidates
    """
    filter_instance = get_negative_filter()
    return filter_instance.filter_candidates(candidates, excluded_attributes, embeddings_cache)

