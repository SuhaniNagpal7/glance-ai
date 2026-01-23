"""
Fashion Search Engine Pipeline

Orchestrates retriever, re-ranker, and formatter into complete end-to-end search system.
"""

from typing import List, Dict, Optional, Union
from .retriever import FashionRetriever, get_retriever
from .reranker import FashionReRanker, get_reranker
from .results import ResultFormatter, get_formatter, format_search_results
from .query_processor import FashionQueryProcessor, get_query_processor, QueryAttributes
from .negative_filter import NegativeFilter, get_negative_filter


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
                 default_top_k_candidates: int = 200,  # Increased to compensate for filtering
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

        self.negative_filter = get_negative_filter()

        self.formatter = ResultFormatter(
            max_garments_display=max_garments_display,
            max_colors_display=max_colors_display
        )

        if self.verbose:
            print("✅ Fashion Search Engine ready!")
            print(f"   Indexed images: {self.retriever.get_image_count()}")
            print(f"   Dynamic re-ranking: ENABLED")
            print(f"   Fashion-CLIP: Used only for initial retrieval")
            print(f"   Negative filtering: ENABLED")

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

        # Phase 1.5: Negative filtering (if exclusions present)
        excluded_attributes = self._extract_excluded_attributes(query_attributes)
        
        # Debug: Always log excluded attributes (even if verbose is off)
        if excluded_attributes and any(excluded_attributes.values()):
            excluded_counts = {k: len(v) for k, v in excluded_attributes.items() if v}
            print(f"   🚫 Phase 1.5: Applying negative filters... Excluding: {excluded_counts}")
            
            initial_count = len(candidates)
            candidates = self.negative_filter.filter_candidates(
                candidates,
                excluded_attributes,
                embeddings_cache=self.retriever.unified_embeddings,
                verbose=True  # Always verbose for filtering to debug
            )
            
            filtered_count = len(candidates)
            excluded_count = initial_count - filtered_count
            print(f"   ✅ Filtered: {excluded_count} excluded, {filtered_count} remaining")
            
            # Handle case where filtering removes all candidates
            if not candidates:
                if self.verbose:
                    print("   ⚠️  All candidates filtered out. Trying relaxed thresholds...")
                # Try with relaxed thresholds
                candidates = self.retriever.search(query, top_k=top_k_candidates * 2)  # Get more candidates
                candidates = self.negative_filter.filter_with_relaxed_thresholds(
                    candidates,
                    excluded_attributes,
                    embeddings_cache=self.retriever.unified_embeddings,
                    relaxation_factor=0.15
                )
                
                if not candidates:
                    if self.verbose:
                        print("   ❌ No results after filtering. Returning empty response.")
                    return self._create_empty_response(query, message="No results found matching your criteria. Try removing some exclusions.")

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
                    'query_processor': 'Fashion Query Processor',
                    'negative_filter': 'Threshold-based exclusion'
                },
                'dynamic_weighting': True,
                'fashion_clip_in_reranking': False,
                'negative_filtering': bool(excluded_attributes and any(excluded_attributes.values())),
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

    def _create_empty_response(self, query: str, message: Optional[str] = None) -> Dict[str, any]:
        """Create response when no results are found."""
        response = {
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
                    'formatter': 'Explanation generator',
                    'negative_filter': 'Threshold-based exclusion'
                },
                'weights_used': self.reranker.get_weights(),
                'index_info': self.retriever.get_index_info()
            },
            'summary': {'total_results': 0}
        }
        if message:
            response['message'] = message
        return response

    def _extract_excluded_attributes(self, query_attributes: Optional[QueryAttributes]) -> Dict[str, List]:
        """
        Extract excluded attributes from QueryAttributes into a dict format.

        Args:
            query_attributes: QueryAttributes object

        Returns:
            Dict with excluded attributes (empty lists if no exclusions)
        """
        if not query_attributes:
            return {}

        return {
            'excluded_colors': query_attributes.excluded_colors or [],
            'excluded_garments': query_attributes.excluded_garments or [],
            'excluded_color_garment_pairs': query_attributes.excluded_color_garment_pairs or [],
            'excluded_scenes': query_attributes.excluded_scenes or [],
            'excluded_styles': query_attributes.excluded_styles or []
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
    # Force re-initialization if negative_filter is missing (for hot reload)
    if _engine is not None and (not hasattr(_engine, 'negative_filter') or _engine.negative_filter is None):
        print("⚠️  Re-initializing engine to add negative filter...")
        _engine = None
    
    if _engine is None:
        _engine = FashionSearchEngine(**kwargs)
    # Ensure negative filter is initialized (for backward compatibility)
    if not hasattr(_engine, 'negative_filter') or _engine.negative_filter is None:
        from .negative_filter import get_negative_filter
        _engine.negative_filter = get_negative_filter()
    return _engine

def reset_search_engine():
    """Reset the global search engine instance (useful for testing/reloading)."""
    global _engine
    _engine = None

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
