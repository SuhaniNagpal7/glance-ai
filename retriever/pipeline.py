"""
Fashion Search Engine Pipeline

Orchestrates retriever, re-ranker, and formatter into complete end-to-end search system.
"""

from typing import List, Dict, Optional, Union
from .retriever import FashionRetriever, get_retriever
from .reranker import FashionReRanker, get_reranker
from .results import ResultFormatter, get_formatter, format_search_results
from .query_processor import FashionQueryProcessor, get_query_processor, QueryAttributes


class FashionSearchEngine:
    """Complete fashion search engine orchestrating retrieval, re-ranking, and formatting."""

    def __init__(self,
                 # Retriever settings
                 index_path: str = "data/processed/fashion.index",
                 unified_embeddings_path: str = "data/processed/unified_embeddings.npy",
                 metadata_path: str = "data/processed/metadata.json",

                 # Re-ranker settings (dynamic weighting, no Fashion-CLIP)
                 dynamic_weighting: bool = True,

                 # Formatter settings
                 max_garments_display: int = 3,
                 max_colors_display: int = 3,

                 # Pipeline settings
                 default_top_k_candidates: int = 100,
                 default_top_k_results: int = 20,
                 verbose: bool = False):
        """
        Initialize complete search engine with all components.

        Args:
            index_path: Path to fashion-only FAISS index file
            unified_embeddings_path: Path to unified embeddings numpy file
            metadata_path: Path to metadata JSON file
            dynamic_weighting: Whether to use dynamic weighting (no Fashion-CLIP in re-ranking)
            max_garments_display: Max garments to display in results
            max_colors_display: Max colors to display in results
            default_top_k_candidates: Default candidates for re-ranking
            default_top_k_results: Default final results count
            verbose: Enable detailed progress logging
        """
        self.verbose = verbose
        self.default_top_k_candidates = default_top_k_candidates
        self.default_top_k_results = default_top_k_results

        if self.verbose:
            print("🔧 Initializing Fashion Search Engine...")

        # Initialize components
        self.retriever = FashionRetriever(
            index_path=index_path,
            unified_embeddings_path=unified_embeddings_path,
            metadata_path=metadata_path
        )

        self.reranker = FashionReRanker(
            dynamic_weighting=True     # Enable smart dynamic weighting (no Fashion-CLIP)
        )

        self.formatter = ResultFormatter(
            max_garments_display=max_garments_display,
            max_colors_display=max_colors_display
        )

        if self.verbose:
            print("✅ Fashion Search Engine ready!")
            print(f"   Indexed images: {self.retriever.get_image_count()}")
            print(f"   Dynamic re-ranking: ENABLED")
            print(f"   Fashion-CLIP: Used only for initial retrieval")

    def search(self,
               query: str,
               top_k_candidates: Optional[int] = None,
               top_k_results: Optional[int] = None,
               include_explanations: bool = True,
               reranker_weights: Optional[Dict[str, float]] = None,
               save_query_attributes: bool = True) -> Dict[str, any]:
        """
        Perform complete fashion image search with retrieval and re-ranking.

        Args:
            query: Natural language search query
            top_k_candidates: Number of candidates for re-ranking
            top_k_results: Number of final results to return
            include_explanations: Include natural language explanations
            reranker_weights: Optional custom re-ranker weights
            save_query_attributes: Save extracted query attributes to JSON file

        Returns:
            Dict with search results, metadata, and statistics
        """
        if not query or not isinstance(query, str):
            raise ValueError("Query must be a non-empty string")

        # Set defaults
        top_k_candidates = top_k_candidates or self.default_top_k_candidates
        top_k_results = top_k_results or self.default_top_k_results

        if self.verbose:
            print(f"🔍 Searching for: '{query}'")
            print(f"   Candidates: {top_k_candidates}, Results: {top_k_results}")

        # Phase 0: Query Processing
        if self.verbose:
            print("   📝 Phase 0: Processing query...")
        query_processor = get_query_processor()
        query_attributes = query_processor.process_query(query)

        # Save query attributes if requested
        query_attributes_file = None
        if save_query_attributes:
            import os
            query_dir = "data/queries"
            os.makedirs(query_dir, exist_ok=True)

            # Generate safe filename
            import re
            safe_query = re.sub(r'[^\w\s-]', '', query.lower())
            safe_query = re.sub(r'\s+', '_', safe_query)[:50]
            query_attributes_file = os.path.join(query_dir, f"query_{safe_query}.json")
            query_attributes.save_to_file(query_attributes_file)

            if self.verbose:
                print(f"   ✅ Query attributes saved to: {query_attributes_file}")

        # Phase 1: Initial retrieval
        if self.verbose:
            print("   📊 Phase 1: Initial retrieval...")
        candidates = self.retriever.search(query, top_k=top_k_candidates)

        if not candidates:
            return self._create_empty_response(query)

        if self.verbose:
            print(f"   ✅ Found {len(candidates)} candidates")

        # Phase 2: Re-ranking
        if self.verbose:
            print("   🔄 Phase 2: Re-ranking...")

        # Apply custom weights if provided
        if reranker_weights:
            original_weights = self.reranker.get_weights()
            self.reranker.set_weights(**reranker_weights)

        # Parse query attributes for reranker
        query_attrs_dict = None
        if query_attributes:
            # query_attributes is already a QueryAttributes object, convert to dict
            query_attrs_dict = query_attributes.__dict__

        # Pass embeddings cache and query attributes for scene/style similarity
        reranked = self.reranker.rerank(query, candidates,
                                       embeddings_cache=self.retriever.unified_embeddings,
                                       query_attributes=query_attrs_dict)

        # Restore original weights
        if reranker_weights:
            self.reranker.set_weights(**original_weights)

        if self.verbose:
            print("   ✅ Re-ranked results")

        # Phase 3: Formatting
        if self.verbose:
            print("   🎨 Phase 3: Formatting results...")
        formatted_results = self.formatter.format_results(
            reranked,
            top_k=top_k_results,
            include_explanations=include_explanations
        )

        if self.verbose:
            print("   ✅ Formatted results")

        # Create complete response
        response = {
            'query': query,
            'query_attributes': query_attributes.to_json() if query_attributes else None,
            'total_candidates': len(candidates),
            'total_results': len(formatted_results),
            'results': formatted_results,
            'search_metadata': {
                'timestamp': formatted_results[0]['timestamp'] if formatted_results else None,
                'engine_version': '1.0.0',
                'components': {
                    'retriever': 'Fashion-CLIP + FAISS',
                    'reranker': 'Dynamic multi-attribute fusion (no Fashion-CLIP)',
                    'formatter': 'Explanation generator',
                    'query_processor': 'Fashion Query Processor'
                },
                'dynamic_weighting': True,
                'fashion_clip_in_reranking': False,
                'index_info': self.retriever.get_index_info()
            }
        }

        # Clean up: Delete the query attributes file after processing
        if query_attributes_file and os.path.exists(query_attributes_file):
            try:
                os.remove(query_attributes_file)
                if self.verbose:
                    print(f"   🗑️  Cleaned up query attributes file")
            except Exception as e:
                if self.verbose:
                    print(f"   ⚠️  Failed to clean up query file: {e}")

        # Add summary statistics
        if formatted_results:
            response['summary'] = self.formatter.get_summary_stats(formatted_results)

        if self.verbose:
            print(f"🎯 Search complete! Returned {len(formatted_results)} results")

        return response

    def _create_empty_response(self, query: str) -> Dict[str, any]:
        """Create response when no results are found."""
        return {
            'query': query,
            'total_candidates': 0,
            'total_results': 0,
            'results': [],
            'search_metadata': {
                'timestamp': None,
                'engine_version': '1.0.0',
                'components': {
                    'retriever': 'Fashion-CLIP + FAISS',
                    'reranker': 'Multi-attribute weighted fusion',
                    'formatter': 'Explanation generator'
                },
                'weights_used': self.reranker.get_weights(),
                'index_info': self.retriever.get_index_info()
            },
            'summary': {'total_results': 0}
        }

    def update_weights(self, **weights):
        """Update re-ranker weights."""
        self.reranker.set_weights(**weights)
        if self.verbose:
            print(f"Updated weights: {self.reranker.get_weights()}")

    def get_engine_info(self) -> Dict[str, any]:
        """Get information about the search engine."""
        return {
            'indexed_images': self.retriever.get_image_count(),
            'index_info': self.retriever.get_index_info(),
            'reranker_weights': self.reranker.get_weights(),
            'default_settings': {
                'candidates': self.default_top_k_candidates,
                'results': self.default_top_k_results
            }
        }


# Global instance for easy access
_engine = None

def get_search_engine(**kwargs) -> FashionSearchEngine:
    """Get global search engine instance (singleton pattern)."""
    global _engine
    if _engine is None:
        _engine = FashionSearchEngine(**kwargs)
    return _engine

def search_fashion(query: str, **kwargs) -> Dict[str, any]:
    """
    Convenience function for fashion search.

    Args:
        query: Search query
        **kwargs: Additional search parameters

    Returns:
        Complete search response
    """
    engine = get_search_engine()
    return engine.search(query, **kwargs)
