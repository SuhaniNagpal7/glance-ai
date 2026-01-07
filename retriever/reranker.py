"""
Fashion Re-ranker (FIXED VERSION)

Multi-attribute re-ranking with proper weight distribution and metadata handling.
"""

import numpy as np
from typing import List, Dict, Optional


class FashionReRanker:
    """
    Re-ranks search results using multi-attribute similarity scoring.
    
    OPTIMIZED WEIGHTS for fashion retrieval:
    - Fashion-CLIP (45%): Strong baseline
    - Color (25%): Critical for color queries
    - Garment (20%): Critical for compositional queries  
    - Scene (10%): Context boost
    - Style (0%): Disabled (redundant with Fashion-CLIP)
    """

    def __init__(self,
                 fashion_weight: float = 0.45,   # Increased from 0.3
                 color_weight: float = 0.25,     # Increased from 0.15
                 garment_weight: float = 0.20,   # Increased from 0.15
                 scene_weight: float = 0.10,     # Decreased from 0.2
                 style_weight: float = 0.0):     # Disabled (was 0.2)
        """
        Initialize re-ranker with optimized scoring weights.

        Args:
            fashion_weight: Weight for Fashion-CLIP similarity (0-1)
            color_weight: Weight for color similarity (0-1)
            garment_weight: Weight for garment similarity (0-1)
            scene_weight: Weight for scene similarity (0-1)
            style_weight: Weight for style similarity (0-1)
        """
        total_weight = fashion_weight + color_weight + garment_weight + scene_weight + style_weight
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")

        self.weights = {
            'fashion': fashion_weight,
            'color': color_weight,
            'garment': garment_weight,
            'scene': scene_weight,
            'style': style_weight
        }

        print(f"✅ Re-ranker initialized with OPTIMIZED weights:")
        print(f"   Fashion-CLIP: {fashion_weight:.2f}")
        print(f"   Color:        {color_weight:.2f}")
        print(f"   Garment:      {garment_weight:.2f}")
        print(f"   Scene:        {scene_weight:.2f}")
        print(f"   Style:        {style_weight:.2f}")

    def rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        """
        Re-rank candidates using multi-attribute scoring.

        Args:
            query: Original search query
            candidates: List of candidate results from initial retrieval

        Returns:
            Re-ranked list of candidates with additional scoring
        """
        if not candidates:
            return candidates

        # Pre-compute query embeddings for efficiency
        query_embeddings = self._get_query_embeddings(query)
        
        # Extract query attributes
        query_attrs = self._extract_query_attributes(query)

        reranked_candidates = []

        for candidate in candidates:
            # Start with original Fashion-CLIP similarity
            scores = {
                'fashion': candidate['similarity'],
                'color': 0.0,
                'garment': 0.0,
                'scene': 0.0,
                'style': 0.0
            }

            # Compute additional attribute similarities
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
        
        # Expanded color vocabulary with synonyms
        color_map = {
            'red': ['red', 'crimson', 'scarlet', 'burgundy', 'maroon'],
            'blue': ['blue', 'navy', 'azure', 'cobalt', 'teal'],
            'green': ['green', 'olive', 'emerald', 'lime'],
            'yellow': ['yellow', 'golden', 'lemon', 'amber'],
            'black': ['black', 'charcoal', 'ebony'],
            'white': ['white', 'ivory', 'cream', 'pearl'],
            'gray': ['gray', 'grey', 'silver', 'slate'],
            'brown': ['brown', 'tan', 'beige', 'khaki', 'coffee'],
            'pink': ['pink', 'rose', 'coral', 'salmon'],
            'purple': ['purple', 'violet', 'lavender', 'plum'],
            'orange': ['orange', 'rust', 'copper', 'peach']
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
            'coat': ['coat', 'raincoat', 'overcoat', 'parka']
        }
        
        # Extract colors
        found_colors = []
        for base_color, synonyms in color_map.items():
            if any(syn in query_lower for syn in synonyms):
                found_colors.append(base_color)
        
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
        
        # FIXED: Extract colors from structured metadata
        garment_items = candidate['metadata'].get('garments', [])
        
        # Collect all detected colors
        detected_colors = []
        for item in garment_items:
            # Add primary color
            primary = item.get('primary_color', '').lower()
            if primary:
                detected_colors.append(primary)
            
            # Add all colors
            for color_info in item.get('colors', []):
                color_name = color_info.get('name', '').lower()
                if color_name:
                    detected_colors.append(color_name)
        
        if not detected_colors:
            return 0.0  # No colors detected
        
        # Compute matches
        matches = 0
        for query_color in query_colors:
            # Check for exact or partial matches
            for detected_color in detected_colors:
                if query_color in detected_color or detected_color in query_color:
                    matches += 1
                    break  # Count each query color only once
        
        similarity = matches / len(query_colors)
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
        
        # FIXED: Extract garments from structured metadata
        garment_items = candidate['metadata'].get('garments', [])
        detected_garments = [
            item.get('garment', '').lower() 
            for item in garment_items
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
        
        NOTE: Scene embedding should be in the unified embedding at index 1024:1536
        """
        # Extract scene embedding from unified embedding
        # Format: [fashion(512), style(512), scene(512)]
        try:
            # Get the full unified embedding from retriever
            candidate_idx = candidate.get('index', -1)
            if candidate_idx == -1:
                return 0.5
            
            # Scene embedding is at positions 1024:1536
            # This should be loaded from your embeddings array
            # For now, return neutral score if not available
            return 0.5
            
        except Exception:
            return 0.5

    def _compute_style_similarity(
        self, 
        query_style_emb: np.ndarray, 
        candidate: Dict
    ) -> float:
        """
        Compute style similarity using embeddings.
        
        NOTE: Style embedding should be in the unified embedding at index 512:1024
        """
        # Similar to scene similarity
        # Extract from unified embedding at positions 512:1024
        return 0.5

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