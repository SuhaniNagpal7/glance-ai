"""
Fashion Search Results Formatter

Formats and enriches search results with explanations, confidence scores, and clean metadata.
"""

import os
from typing import List, Dict, Optional
from datetime import datetime


class ResultFormatter:
    """Formats search results with explanations and metadata enrichment."""

    def __init__(self, max_garments_display: int = 3, max_colors_display: int = 3):
        """
        Initialize result formatter with display limits.

        Args:
            max_garments_display: Max garments to show in results
            max_colors_display: Max colors to show in results
        """
        self.max_garments = max_garments_display
        self.max_colors = max_colors_display

    def format_results(self,
                      results: List[Dict],
                      top_k: int = 10,
                      include_explanations: bool = True) -> List[Dict]:
        """
        Format and enrich search results with metadata and explanations.

        Args:
            results: Re-ranked search results from re-ranker
            top_k: Number of top results to return
            include_explanations: Generate natural language explanations

        Returns:
            Formatted results with confidence scores and attribute breakdowns
        """
        if not results:
            return []

        formatted_results = []

        for rank, result in enumerate(results[:top_k], 1):
            formatted_result = self._format_single_result(result, rank, include_explanations)
            formatted_results.append(formatted_result)

        return formatted_results

    def _format_single_result(self, result: Dict, rank: int, include_explanations: bool) -> Dict:
        """Format a single search result."""
        # Extract basic information
        image_path = result['image_path']
        image_name = os.path.basename(image_path)
        rerank_score = result.get('rerank_score', 0.0)

        # Extract metadata
        metadata = result.get('metadata', {})
        garments = metadata.get('garments', [])
        colors = metadata.get('all_colors', [])

        # Create formatted result
        formatted = {
            'rank': rank,
            'image_path': image_path,
            'image_name': image_name,
            'confidence_score': self._calculate_confidence_score(rerank_score),
            'similarity_score': round(float(rerank_score), 3),
            'timestamp': datetime.now().isoformat(),
            'detected_attributes': {
                'garments': garments[:self.max_garments],
                'colors': colors[:self.max_colors],
                'total_garments': len(garments),
                'total_colors': len(colors)
            }
        }

        # Add explanations if requested
        if include_explanations:
            formatted['explanation'] = self._generate_explanation(result, rank)
            formatted['match_reasons'] = self._analyze_match_reasons(result)

        # Add attribute scores breakdown
        if 'attribute_scores' in result:
            formatted['attribute_breakdown'] = {
                attr: round(float(score), 3)
                for attr, score in result['attribute_scores'].items()
            }

        return formatted

    def _calculate_confidence_score(self, rerank_score: float) -> float:
        """
        Convert rerank score to a user-friendly confidence percentage.

        Assumes rerank_score is in [0, 1] range from the re-ranker.
        """
        # Convert to percentage with some scaling for better UX
        confidence = min(rerank_score * 100, 100)

        # Apply a small boost for very good matches
        if rerank_score > 0.7:
            confidence = min(confidence * 1.1, 100)

        return round(confidence, 1)

    def _generate_explanation(self, result: Dict, rank: int) -> str:
        """
        Generate a natural language explanation for why this result matches.
        """
        rerank_score = result.get('rerank_score', 0.0)
        metadata = result.get('metadata', {})
        garments = metadata.get('garments', [])
        colors = metadata.get('all_colors', [])

        # Base explanation
        if rerank_score > 0.8:
            base = "Excellent match!"
        elif rerank_score > 0.6:
            base = "Good match!"
        elif rerank_score > 0.4:
            base = "Decent match."
        else:
            base = "Possible match."

        reasons = []

        # Add garment reasons
        if garments:
            garment_text = self._format_list(garments[:2])  # Show top 2 garments
            reasons.append(f"contains {garment_text}")

        # Add color reasons
        if colors:
            color_text = self._format_list(colors[:2])  # Show top 2 colors
            reasons.append(f"features {color_text} colors")

        # Add ranking context
        if rank == 1:
            reasons.append("ranked highest by our multi-attribute matching")
        elif rank <= 3:
            reasons.append("highly ranked in our search results")
        else:
            reasons.append("appears in our top results")

        # Combine reasons
        if reasons:
            explanation = f"{base} This image {', '.join(reasons)}."
        else:
            explanation = f"{base} This image matches your search criteria."

        return explanation

    def _analyze_match_reasons(self, result: Dict) -> Dict[str, any]:
        """
        Analyze and return detailed match reasoning.
        """
        metadata = result.get('metadata', {})
        attribute_scores = result.get('attribute_scores', {})

        reasons = {
            'strong_matches': [],
            'weak_matches': [],
            'missing_elements': []
        }

        # Analyze garment matches
        garments = metadata.get('garments', [])
        if garments:
            reasons['strong_matches'].append({
                'type': 'garments',
                'description': f"Detected garments: {self._format_list(garments[:3])}",
                'score': attribute_scores.get('garment', 0.0)
            })
        else:
            reasons['missing_elements'].append('No garments detected')

        # Analyze color matches
        colors = metadata.get('all_colors', [])
        if colors:
            reasons['strong_matches'].append({
                'type': 'colors',
                'description': f"Detected colors: {self._format_list(colors[:3])}",
                'score': attribute_scores.get('color', 0.0)
            })
        else:
            reasons['missing_elements'].append('No colors detected')

        # Analyze style/scene scores
        style_score = attribute_scores.get('style', 0.0)
        scene_score = attribute_scores.get('scene', 0.0)

        if style_score > 0.6:
            reasons['strong_matches'].append({
                'type': 'style',
                'description': 'Style embedding matches well',
                'score': style_score
            })
        elif style_score > 0.3:
            reasons['weak_matches'].append({
                'type': 'style',
                'description': 'Style embedding has moderate match',
                'score': style_score
            })

        if scene_score > 0.6:
            reasons['strong_matches'].append({
                'type': 'scene',
                'description': 'Scene embedding matches well',
                'score': scene_score
            })
        elif scene_score > 0.3:
            reasons['weak_matches'].append({
                'type': 'scene',
                'description': 'Scene embedding has moderate match',
                'score': scene_score
            })

        return reasons

    def _format_list(self, items: List[str]) -> str:
        """Format a list of items into readable text."""
        if not items:
            return "none"

        if len(items) == 1:
            return items[0]
        elif len(items) == 2:
            return f"{items[0]} and {items[1]}"
        else:
            return f"{', '.join(items[:-1])}, and {items[-1]}"

    def get_summary_stats(self, results: List[Dict]) -> Dict[str, any]:
        """
        Generate summary statistics for a set of results.
        """
        if not results:
            return {'total_results': 0}

        scores = [r.get('similarity_score', 0) for r in results]
        confidences = [r.get('confidence_score', 0) for r in results]

        return {
            'total_results': len(results),
            'average_similarity': round(sum(scores) / len(scores), 3),
            'average_confidence': round(sum(confidences) / len(confidences), 1),
            'max_similarity': max(scores),
            'max_confidence': max(confidences),
            'min_similarity': min(scores),
            'min_confidence': min(confidences)
        }


# Global instance
_formatter = None

def get_formatter(**kwargs) -> ResultFormatter:
    """Get global result formatter instance (singleton pattern)."""
    global _formatter
    if _formatter is None:
        _formatter = ResultFormatter(**kwargs)
    return _formatter

def format_search_results(results: List[Dict], top_k: int = 10, **kwargs) -> List[Dict]:
    """
    Convenience function for formatting search results.

    Args:
        results: Re-ranked search results
        top_k: Number of top results to return
        **kwargs: Additional formatter options

    Returns:
        Formatted results with explanations and metadata
    """
    formatter = get_formatter()
    return formatter.format_results(results, top_k=top_k, **kwargs)

def get_results_summary(results: List[Dict]) -> Dict[str, any]:
    """
    Get summary statistics for formatted results.

    Args:
        results: Formatted search results

    Returns:
        Summary statistics dictionary
    """
    formatter = get_formatter()
    return formatter.get_summary_stats(results)
