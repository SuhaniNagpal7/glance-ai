"""
Fashion Re-ranker

Multi-attribute re-ranking to improve retrieval results beyond Fashion-CLIP similarity.
Adds scoring for Style, Scene, Color, and Garment attributes.
"""

import numpy as np
from typing import List, Dict, Optional
from indexer.attributes import (
    match_style_query,
    match_scene_query,
    get_color_embedding,
    get_garment_embedding
)


class FashionReRanker:
    """
    Re-ranks search results using multi-attribute similarity scoring.
    """

    def __init__(self,
                 style_weight: float = 0.2,
                 scene_weight: float = 0.2,
                 color_weight: float = 0.15,
                 garment_weight: float = 0.15,
                 fashion_weight: float = 0.3):
        """
        Initialize re-ranker with scoring weights.

        Args:
            style_weight: Weight for style similarity (0-1)
            scene_weight: Weight for scene similarity (0-1)
            color_weight: Weight for color similarity (0-1)
            garment_weight: Weight for garment similarity (0-1)
            fashion_weight: Weight for original Fashion-CLIP similarity (0-1)
        """
        total_weight = style_weight + scene_weight + color_weight + garment_weight + fashion_weight
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")

        self.weights = {
            'style': style_weight,
            'scene': scene_weight,
            'color': color_weight,
            'garment': garment_weight,
            'fashion': fashion_weight
        }

        print(f"Re-ranker initialized with weights: {self.weights}")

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

        reranked_candidates = []

        for candidate in candidates:
            # Start with original Fashion-CLIP similarity
            scores = {
                'fashion': candidate['similarity'],
                'style': 0.0,
                'scene': 0.0,
                'color': 0.0,
                'garment': 0.0
            }

            # Compute additional attribute similarities
            scores['style'] = self._compute_style_similarity(query_embeddings['style'], candidate)
            scores['scene'] = self._compute_scene_similarity(query_embeddings['scene'], candidate)
            scores['color'] = self._compute_color_similarity(query, candidate)
            scores['garment'] = self._compute_garment_similarity(query, candidate)

            # Compute weighted final score
            final_score = sum(scores[attr] * weight for attr, weight in self.weights.items())

            # Create re-ranked result
            reranked_result = candidate.copy()
            reranked_result['rerank_score'] = float(final_score)
            reranked_result['attribute_scores'] = scores
            reranked_result['weights'] = self.weights.copy()

            reranked_candidates.append(reranked_result)

        # Sort by re-ranked score (descending)
        reranked_candidates.sort(key=lambda x: x['rerank_score'], reverse=True)

        return reranked_candidates

    def _get_query_embeddings(self, query: str) -> Dict[str, np.ndarray]:
        """Get embeddings for different attributes from the query."""
        return {
            'style': match_style_query(query),
            'scene': match_scene_query(query)
        }

    def _compute_style_similarity(self, query_style_emb: np.ndarray, candidate: Dict) -> float:
        """
        Compute style similarity between query and candidate image.

        Uses pre-computed style embedding from metadata if available,
        otherwise returns neutral score.
        """
        # For now, if we don't have style embedding in metadata, return neutral score
        # This can be improved by computing style embedding on-the-fly
        if 'style_embedding' in candidate['metadata']:
            candidate_style_emb = np.array(candidate['metadata']['style_embedding'])
            similarity = np.dot(query_style_emb, candidate_style_emb)
            return max(0.0, min(1.0, similarity))  # Clamp to [0,1]

        # Neutral score when style embedding not available
        return 0.5

    def _compute_scene_similarity(self, query_scene_emb: np.ndarray, candidate: Dict) -> float:
        """
        Compute scene similarity between query and candidate image.

        Uses pre-computed scene embedding from metadata if available,
        otherwise returns neutral score.
        """
        if 'scene_embedding' in candidate['metadata']:
            candidate_scene_emb = np.array(candidate['metadata']['scene_embedding'])
            similarity = np.dot(query_scene_emb, candidate_scene_emb)
            return max(0.0, min(1.0, similarity))  # Clamp to [0,1]

        # Neutral score when scene embedding not available
        return 0.5

    def _compute_color_similarity(self, query: str, candidate: Dict) -> float:
        """
        Compute color similarity between query and detected colors in image.

        Extracts color terms from query and compares with detected colors.
        """
        query_lower = query.lower()

        # Extract potential color terms from query
        color_terms = []
        detected_colors = candidate['metadata'].get('all_colors', [])

        # Simple color matching - can be improved with better NLP
        common_colors = ['red', 'blue', 'green', 'yellow', 'black', 'white',
                        'gray', 'grey', 'pink', 'purple', 'orange', 'brown']

        for color in common_colors:
            if color in query_lower:
                color_terms.append(color)

        if not color_terms:
            return 0.5  # Neutral score when no colors mentioned

        # Compute similarity based on color matches
        matches = 0
        for query_color in color_terms:
            # Check for exact matches and similar colors
            for detected_color in detected_colors:
                detected_lower = detected_color.lower()
                if query_color in detected_lower or detected_lower in query_color:
                    matches += 1
                    break

        similarity = matches / len(color_terms) if color_terms else 0.5
        return max(0.0, min(1.0, similarity))

    def _compute_garment_similarity(self, query: str, candidate: Dict) -> float:
        """
        Compute garment similarity between query and detected garments in image.

        Extracts garment terms from query and compares with detected garments.
        """
        query_lower = query.lower()
        detected_garments = candidate['metadata'].get('garments', [])

        # Common garment terms
        garment_terms = ['shirt', 'dress', 'pants', 'jacket', 'coat', 'skirt',
                        'jeans', 'sweater', 'hoodie', 'hat', 'shoes', 'sneakers',
                        'boots', 'tie', 'belt', 'scarf', 'gloves']

        # Extract garment terms from query
        query_garments = []
        for garment in garment_terms:
            if garment in query_lower:
                query_garments.append(garment)

        if not query_garments:
            return 0.5  # Neutral score when no garments mentioned

        # Compute similarity based on garment matches
        matches = 0
        for query_garment in query_garments:
            for detected_garment in detected_garments:
                detected_lower = detected_garment.lower().replace('-', ' ')
                if query_garment in detected_lower:
                    matches += 1
                    break

        similarity = matches / len(query_garments) if query_garments else 0.5
        return max(0.0, min(1.0, similarity))

    def get_weights(self) -> Dict[str, float]:
        """Get current scoring weights."""
        return self.weights.copy()

    def set_weights(self, **weights):
        """Update scoring weights."""
        valid_keys = {'style', 'scene', 'color', 'garment', 'fashion'}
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

        print(f"Updated weights: {self.weights}")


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
