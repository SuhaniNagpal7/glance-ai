"""
Fashion Search Engine

Complete retrieval system for fashion image search using multi-modal embeddings.
"""

from .retriever import FashionRetriever, get_retriever, search_images
from .reranker import FashionReRanker, get_reranker, rerank_results
from .results import ResultFormatter, get_formatter, format_search_results, get_results_summary
from .pipeline import FashionSearchEngine, get_search_engine, search_fashion, reset_search_engine
from .query_processor import QueryAttributes, FashionQueryProcessor, get_query_processor, process_fashion_query
from .negative_filter import NegativeFilter, get_negative_filter, filter_candidates

__all__ = [
    # Retriever
    'FashionRetriever',
    'get_retriever',
    'search_images',
    # Re-ranker
    'FashionReRanker',
    'get_reranker',
    'rerank_results',
    # Results
    'ResultFormatter',
    'get_formatter',
    'format_search_results',
    'get_results_summary',
    # Pipeline
    'FashionSearchEngine',
    'get_search_engine',
    'search_fashion',
    'reset_search_engine',
    # Query Processing
    'QueryAttributes',
    'FashionQueryProcessor',
    'get_query_processor',
    'process_fashion_query',
    # Negative Filtering
    'NegativeFilter',
    'get_negative_filter',
    'filter_candidates'
]
