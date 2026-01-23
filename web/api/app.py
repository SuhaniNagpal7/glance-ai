"""
Fashion Search API

FastAPI backend providing REST endpoints for the fashion search engine.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict, List, Any
import os
import base64
from PIL import Image
import io
import tempfile
import numpy as np

# Import our search engine
import sys
import os
# Add project root to Python path and change working directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)
os.chdir(project_root)  # Change working directory to project root

# Force reload of retriever module to ensure latest code
if 'retriever' in sys.modules:
    import importlib
    import retriever
    import retriever.pipeline
    import retriever.negative_filter
    import retriever.query_processor
    importlib.reload(retriever.query_processor)
    importlib.reload(retriever.negative_filter)
    importlib.reload(retriever.pipeline)
    importlib.reload(retriever)

from retriever import search_fashion, reset_search_engine

# Reset engine on startup to ensure fresh instance
reset_search_engine()
from indexer.attributes import get_embedding as get_fashion_embedding

app = FastAPI(
    title="Fashion Search API",
    description="AI-powered fashion image search",
    version="1.0.0"
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SearchRequest(BaseModel):
    query: str
    top_k_results: Optional[int] = 10
    include_explanations: Optional[bool] = True

class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: List[Dict[str, Any]]
    summary: Optional[Dict[str, Any]] = None

def search_by_image(uploaded_image_path: str, top_k_results: int = 12, attribute_weights: Dict[str, bool] = None) -> Dict[str, Any]:
    """
    Search for similar fashion images using an uploaded image with attribute extraction and re-ranking.

    Args:
        uploaded_image_path: Path to the uploaded image file
        top_k_results: Number of similar results to return
        attribute_weights: User-selected attributes to prioritize

    Returns:
        Search results with similar fashion images
    """
    try:
        # Set default attribute weights if not provided
        if attribute_weights is None:
            attribute_weights = {"color": True, "garment": True, "scene": False, "style": False}

        print(f"🔍 Extracting attributes from uploaded image...")

        # Extract attributes from the uploaded image
        from indexer.attributes import (
            detect_color, detect_garments, get_scene_embedding, get_style_embedding,
            get_color_embedding, get_garment_embedding, match_scene_query, match_style_query
        )

        # Extract garments and colors together (colors from garment crops only, not background)
        detected_colors = []
        detected_garments = []
        try:
            from indexer.attributes import detect_garments_with_colors
            import tempfile
            
            # Use temporary directory for garment crops (will be auto-deleted)
            with tempfile.TemporaryDirectory() as temp_dir:
                garments_with_colors = detect_garments_with_colors(
                    uploaded_image_path, 
                    output_dir=temp_dir,
                    n_colors=3
                )
                
                # Extract garment names and colors from detected garments
                # Prioritize the first/largest garment's colors
                all_colors = []
                primary_garment_colors = []  # Colors from the most prominent garment
                
                for idx, item in enumerate(garments_with_colors):
                    garment_name = item.get('garment', '')
                    if garment_name:
                        detected_garments.append(garment_name)
                    
                    # Get colors from this garment
                    garment_colors = []
                    if 'primary_color' in item and item['primary_color'] != 'unknown':
                        color_name = item['primary_color']
                        garment_colors.append(color_name)
                        if color_name not in all_colors:
                            all_colors.append(color_name)
                    
                    if 'colors' in item:
                        for color_info in item['colors']:
                            if isinstance(color_info, dict):
                                color_name = color_info.get('name', '')
                                if color_name:
                                    garment_colors.append(color_name)
                                    if color_name not in all_colors:
                                        all_colors.append(color_name)
                    
                    # Store colors from the first (most prominent) garment separately
                    if idx == 0 and garment_colors:
                        primary_garment_colors = garment_colors
                
                # Prioritize colorful colors over neutral ones (white, gray, black, silver)
                neutral_colors = {'white', 'gray', 'grey', 'black', 'silver', 'charcoal', 'off-white', 'ivory', 'cream'}
                
                # First, prioritize colors from the primary garment
                if primary_garment_colors:
                    primary_colorful = [c for c in primary_garment_colors if c.lower() not in neutral_colors]
                    primary_neutral = [c for c in primary_garment_colors if c.lower() in neutral_colors]
                    # Use primary garment colors first
                    detected_colors = primary_colorful[:2] + primary_neutral[:1]
                
                # If we don't have enough from primary garment, add from others
                if len(detected_colors) < 2:
                    colorful_colors = [c for c in all_colors if c.lower() not in neutral_colors and c not in detected_colors]
                    neutral_detected = [c for c in all_colors if c.lower() in neutral_colors and c not in detected_colors]
                    detected_colors.extend(colorful_colors[:2])
                    detected_colors.extend(neutral_detected[:1])
                
                # Limit to top 3
                detected_colors = detected_colors[:3]
                
                if not detected_colors:
                    detected_colors = all_colors[:3]  # Fallback to all if no colors
                
                detected_garments = list(set(detected_garments))[:3]  # Remove duplicates, top 3
                
                print(f"   Detected garments: {detected_garments}")
                print(f"   Detected colors (from garments only): {detected_colors}")
                print(f"   All detected colors (before filtering): {all_colors}")
        except Exception as e:
            print(f"   Garment/color detection failed: {e}")
            # Fallback to separate detection if combined fails
            try:
                colors_result = detect_color(uploaded_image_path)
                if isinstance(colors_result, dict) and 'colors' in colors_result:
                    detected_colors = [color['name'] for color in colors_result['colors'][:3]]
            except Exception as e2:
                print(f"   Fallback color detection also failed: {e2}")
            
            try:
                garments_result = detect_garments(uploaded_image_path)
                if isinstance(garments_result, list):
                    detected_garments = garments_result[:3]
            except Exception as e2:
                print(f"   Fallback garment detection also failed: {e2}")

        # For scene and style, we'll use CLIP to classify against predefined categories
        detected_scenes = []
        detected_styles = []

        # Scene classification using CLIP similarity
        scene_categories = ['office', 'casual', 'formal', 'beach', 'city', 'park', 'home', 'party', 'sports', 'winter']
        try:
            image_scene_embedding = get_scene_embedding(uploaded_image_path)
            # Compare with each scene category
            max_similarity = -1
            best_scene = None
            for scene in scene_categories:
                scene_text_embedding = match_scene_query(scene)
                similarity = np.dot(image_scene_embedding, scene_text_embedding) / (
                    np.linalg.norm(image_scene_embedding) * np.linalg.norm(scene_text_embedding)
                )
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_scene = scene
            if max_similarity > 0.2:  # Threshold for scene detection
                detected_scenes = [best_scene]
            print(f"   Detected scene: {detected_scenes}")
        except Exception as e:
            print(f"   Scene classification failed: {e}")

        # Style classification using CLIP similarity
        style_categories = ['casual', 'formal', 'business', 'bohemian', 'minimalist', 'vintage', 'modern', 'athletic', 'romantic', 'edgy']
        try:
            image_style_embedding = get_style_embedding(uploaded_image_path)
            # Compare with each style category
            max_similarity = -1
            best_style = None
            for style in style_categories:
                style_text_embedding = match_style_query(style)
                similarity = np.dot(image_style_embedding, style_text_embedding) / (
                    np.linalg.norm(image_style_embedding) * np.linalg.norm(style_text_embedding)
                )
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_style = style
            if max_similarity > 0.2:  # Threshold for style detection
                detected_styles = [best_style]
            print(f"   Detected style: {detected_styles}")
        except Exception as e:
            print(f"   Style classification failed: {e}")

        # Create color-garment pairs if both detected
        # Format: list of dicts with 'color' and 'garment' keys (as expected by reranker)
        color_garment_pairs = []
        if detected_colors and detected_garments:
            for color in detected_colors[:2]:  # Limit to top 2 colors
                for garment in detected_garments[:2]:  # Limit to top 2 garments
                    color_garment_pairs.append({
                        'color': color,
                        'garment': garment
                    })

        # Create image attributes in the format expected by the reranker
        image_attributes = {
            'colors': detected_colors,
            'garments': detected_garments,
            'color_garment_pairs': color_garment_pairs,
            'scenes': detected_scenes,
            'styles': detected_styles
        }

        # Step 1: Get Fashion-CLIP embedding from uploaded image
        print(f"🔍 Getting Fashion-CLIP embedding from uploaded image...")
        query_embedding = get_fashion_embedding(uploaded_image_path)
        print(f"   Embedding shape: {query_embedding.shape}")

        # Step 2: Use Fashion-CLIP embedding to search FAISS index directly for top 100 candidates
        from retriever.retriever import get_retriever
        
        retriever = get_retriever()
        print(f"🔍 Searching FAISS index with Fashion-CLIP embedding for top 100 candidates...")
        candidates = retriever.search_by_embedding(query_embedding, top_k=100)
        print(f"   Found {len(candidates)} candidates")

        # Convert candidates to the format expected by reranker
        search_results = {
            'results': candidates
        }

        # Create a synthetic query string for the reranker (it expects a string)
        # We'll use the detected attributes to create a meaningful query
        synthetic_query_parts = []
        if detected_colors:
            synthetic_query_parts.extend(detected_colors)
        if detected_garments:
            synthetic_query_parts.extend(detected_garments)
        if detected_scenes:
            synthetic_query_parts.extend(detected_scenes)
        if detected_styles:
            synthetic_query_parts.extend(detected_styles)

        synthetic_query = ' '.join(synthetic_query_parts) if synthetic_query_parts else "fashion image"
        print(f"🔍 Using synthetic query for re-ranking: '{synthetic_query}'")

        # Now apply user-controlled re-ranking based on selected attributes
        print(f"🔄 Re-ranking with user weights: {attribute_weights}")

        # Use the FashionReRanker with custom weights based on user selection
        from retriever.reranker import FashionReRanker

        # Create custom weights based on user selection
        # Increase color weight significantly when color is selected
        color_weight = 0.6 if attribute_weights.get('color', False) else 0.0
        garment_weight = 0.4 if attribute_weights.get('garment', False) else 0.0
        color_garment_pairs_weight = 0.7 if (attribute_weights.get('color', False) and attribute_weights.get('garment', False)) else 0.0
        
        custom_weights = {
            'fashion': 0.0,  # Not used in re-ranking
            'color': color_weight,
            'garment': garment_weight,
            'color_garment_pairs': color_garment_pairs_weight,
            'scene': 0.2 if attribute_weights.get('scene', False) else 0.0,
            'style': 0.2 if attribute_weights.get('style', False) else 0.0
        }

        # Normalize weights so they sum to a reasonable value
        total_weight = sum(custom_weights.values())
        if total_weight > 0:
            # Scale to 0.9 to leave some room, but keep relative proportions
            scale_factor = 0.9 / total_weight
            for key in custom_weights:
                custom_weights[key] = custom_weights[key] * scale_factor
        else:
            # If no weights selected, use default equal weights
            custom_weights = {
                'fashion': 0.0,
                'color': 0.3,
                'garment': 0.3,
                'color_garment_pairs': 0.3,
                'scene': 0.1,
                'style': 0.1
            }

        # Create reranker with custom weights
        custom_reranker = FashionReRanker(base_fashion_weight=0.0, dynamic_weighting=False)
        custom_reranker.weights = custom_weights

        # Re-rank using the extracted image attributes
        # Pass unified embeddings cache for scene/style similarity calculations
        reranked_candidates = custom_reranker.rerank(
            query=synthetic_query,
            candidates=search_results['results'],
            embeddings_cache=retriever.unified_embeddings,
            query_attributes=image_attributes
        )

        # Post-filter: If we detected colorful colors and color is prioritized, 
        # heavily penalize candidates with only neutral/mismatched colors
        if detected_colors and attribute_weights.get('color', False):
            neutral_colors = {'white', 'gray', 'grey', 'black', 'silver', 'charcoal', 'off-white', 'ivory', 'cream', 'beige'}
            query_has_colorful = any(c.lower() not in neutral_colors for c in detected_colors)
            
            if query_has_colorful:
                # Check each candidate's colors
                for candidate in reranked_candidates:
                    candidate_metadata = candidate.get('metadata', {})
                    candidate_colors = []
                    
                    # Extract candidate colors
                    garment_items = candidate_metadata.get('garments_with_colors', [])
                    if garment_items:
                        for item in garment_items:
                            if 'primary_color' in item and item['primary_color'] != 'unknown':
                                candidate_colors.append(item['primary_color'].lower())
                            if 'colors' in item:
                                for color_info in item['colors']:
                                    if isinstance(color_info, dict):
                                        color_name = color_info.get('name', '').lower()
                                        if color_name:
                                            candidate_colors.append(color_name)
                    else:
                        all_colors_list = candidate_metadata.get('all_colors', [])
                        candidate_colors = [c.lower() for c in all_colors_list if isinstance(c, str)]
                    
                    # Check if candidate only has neutral colors
                    candidate_only_neutral = all(c in neutral_colors for c in candidate_colors) if candidate_colors else False
                    
                    # Check if there's any color match
                    has_color_match = False
                    for query_color in detected_colors:
                        query_color_lower = query_color.lower()
                        if query_color_lower not in neutral_colors:  # Only check colorful query colors
                            for candidate_color in candidate_colors:
                                if query_color_lower == candidate_color or query_color_lower in candidate_color or candidate_color in query_color_lower:
                                    has_color_match = True
                                    break
                            if has_color_match:
                                break
                    
                    # If query wants colorful but candidate is neutral/mismatched, apply penalty
                    if candidate_only_neutral or (not has_color_match and query_has_colorful):
                        # Reduce rerank_score significantly
                        current_score = candidate.get('rerank_score', 0.5)
                        candidate['rerank_score'] = current_score * 0.2  # Heavy penalty
                        candidate['color_mismatch_penalty'] = True  # Flag for debugging

        # Re-sort after penalties
        reranked_candidates.sort(key=lambda x: x.get('rerank_score', 0), reverse=True)
        
        final_results = reranked_candidates[:top_k_results]

        # Format for frontend (same as text search)
        formatted_results = []
        for rank, result in enumerate(final_results, 1):
            # Get image name from path or key
            image_name = result.get('image_name') or os.path.basename(result.get('image_path', '')) or result.get('image_key', '')
            
            formatted_result = {
                'rank': rank,
                'image_name': image_name,
                'image_path': result.get('image_path', ''),
                'similarity_score': round(result.get('rerank_score', result.get('similarity', 0.5)), 3),
                'confidence_score': round(result.get('rerank_score', result.get('similarity', 0.5)) * 100, 1),
                'detected_attributes': result.get('metadata', {}).get('detected_attributes', {}),
                'attribute_explanations': []  # Could add explanations based on reranker output
            }

            formatted_results.append(formatted_result)

        return {
            'query_type': 'image',
            'uploaded_image': os.path.basename(uploaded_image_path),
            'detected_attributes': image_attributes,
            'user_weights': attribute_weights,
            'total_results': len(formatted_results),
            'results': formatted_results,
            'search_metadata': {
                'similarity_method': 'Fashion-CLIP + Attribute-based re-ranking',
                'embedding_dimension': 512,
                'attributes_extracted': list(attribute_weights.keys()),
                'reranking_applied': True
            }
        }

    except Exception as e:
        import traceback
        print(f"Image search error: {e}")
        print(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Image search failed: {str(e)}")


def validate_image_file(file: UploadFile) -> bool:
    """
    Validate uploaded image file.

    Args:
        file: Uploaded file

    Returns:
        True if valid, raises exception if invalid
    """
    # Check file size (max 10MB)
    if file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image file too large (max 10MB)")

    # Check file type
    allowed_types = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp']
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Invalid file type. Only JPG, PNG, WebP allowed")

    return True


def image_to_base64(image_path: str) -> str:
    """Convert image to base64 string for web display with resizing."""
    try:
        with Image.open(image_path) as img:
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # Resize for web display (max 400px width)
            if img.width > 400:
                ratio = 400 / img.width
                new_height = int(img.height * ratio)
                img = img.resize((400, new_height), Image.Resampling.LANCZOS)

            # Convert to base64
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=85)
            img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

            return f"data:image/jpeg;base64,{img_base64}"
    except Exception as e:
        print(f"Error converting image {image_path}: {e}")
        return ""

def format_results_for_frontend(results: List[Dict]) -> List[Dict]:
    """Format search results for React frontend consumption."""
    formatted = []

    for result in results:
        try:
            # Get image path (handle both absolute and relative paths)
            image_path = result.get('image_path', '')

            # Convert relative paths to absolute
            if image_path and not os.path.isabs(image_path):
                # Try relative to project root
                abs_path = os.path.join(project_root, image_path)
                if os.path.exists(abs_path):
                    image_path = abs_path
                # Try relative to data/raw_images
                elif image_path.startswith('data/raw_images/'):
                    abs_path = os.path.join(project_root, image_path)
                    if os.path.exists(abs_path):
                        image_path = abs_path

            # Get base64 encoded image
            image_b64 = image_to_base64(image_path) if image_path and os.path.exists(image_path) else ""

            formatted_result = {
                'rank': result.get('rank', 0),
                'image_name': result.get('image_name', os.path.basename(image_path) if image_path else ''),
                'image_path': image_path,
                'image_base64': image_b64,
                'confidence_score': result.get('confidence_score', 0.0),
                'similarity_score': result.get('similarity_score', 0.0),
                'explanation': result.get('explanation', ''),
                'detected_attributes': result.get('detected_attributes', {}),
                'attribute_breakdown': result.get('attribute_breakdown', {}),
                'match_reasons': result.get('match_reasons', {})
            }

            formatted.append(formatted_result)
        except Exception as e:
            print(f"⚠️  Error formatting result: {e}")
            print(f"   Result keys: {result.keys() if isinstance(result, dict) else 'Not a dict'}")
            continue

    return formatted

@app.post("/api/search", response_model=SearchResponse)
async def search_fashion_images(request: SearchRequest):
    """Search for fashion images using natural language query."""
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        # Perform search using our engine
        # Web API doesn't need query attributes saved to disk
        search_response = search_fashion(
            query=request.query,
            top_k_results=request.top_k_results,
            include_explanations=request.include_explanations,
            save_query_attributes=False  # Disable file saving for web API
        )

        # Format images for frontend
        formatted_results = format_results_for_frontend(search_response['results'])
        
        # Safety check: Remove any white items that might have slipped through
        # This is a backup filter in case the main filtering missed something
        query_attrs = search_response.get('query_attributes')
        if query_attrs:
            import json
            if isinstance(query_attrs, str):
                attrs = json.loads(query_attrs)
            else:
                attrs = query_attrs
            
            excluded_colors = attrs.get('excluded_colors', [])
            if excluded_colors:
                white_variants = ['white', 'ivory', 'cream', 'pearl', 'snow', 'off-white', 'off white']
                excluded_lower = [c.lower() for c in excluded_colors]
                
                # Check if white is excluded
                if any(exc in white_variants for exc in excluded_lower):
                    filtered_results = []
                    for result in formatted_results:
                        colors = result.get('detected_attributes', {}).get('colors', [])
                        colors_lower = [str(c).lower() for c in colors]
                        has_white = any('white' in c or c in white_variants for c in colors_lower)
                        if not has_white:
                            filtered_results.append(result)
                    
                    if len(filtered_results) < len(formatted_results):
                        excluded_count = len(formatted_results) - len(filtered_results)
                        print(f"   🛡️  Post-filter safety check: Removed {excluded_count} white items that slipped through")
                        formatted_results = filtered_results

        # Create response
        response = SearchResponse(
            query=search_response['query'],
            total_results=len(formatted_results),
            results=formatted_results,
            summary=search_response.get('summary')
        )

        return response

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"❌ Search error: {str(e)}")
        print(f"Traceback:\n{error_trace}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/api/search-by-image")
async def search_fashion_by_image(
    file: UploadFile = File(...),
    top_k_results: int = Form(12, description="Number of similar results to return"),
    attribute_weights: str = Form('{"color": true, "garment": true, "scene": false, "style": false}', description="User-selected attribute weights as JSON string")
):
    """
    Search for similar fashion images by uploading an image.

    Upload a fashion image and find visually similar fashion items.
    """
    try:
        # Validate the uploaded file
        validate_image_file(file)

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name

        try:
            # Parse attribute weights
            import json
            weights = json.loads(attribute_weights)
            print(f"🔍 Processing uploaded image: {file.filename} with weights: {weights}")

            # Perform image-based search
            search_response = search_by_image(temp_file_path, top_k_results=top_k_results, attribute_weights=weights)

            # Format images for frontend (same as text search)
            formatted_results = format_results_for_frontend(search_response['results'])

            # Create response
            response = SearchResponse(
                query=f"Image: {file.filename}",
                total_results=len(formatted_results),
                results=formatted_results
            )

            return response

        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_file_path)
            except:
                pass  # Ignore cleanup errors

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"❌ Image search error: {str(e)}")
        print(f"Traceback:\n{error_trace}")
        raise HTTPException(status_code=500, detail=f"Image search failed: {str(e)}")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "fashion-search-api"}

@app.get("/api/stats")
async def get_stats():
    """Get search engine statistics."""
    try:
        from retriever import get_search_engine
        engine = get_search_engine()
        info = engine.get_engine_info()

        return {
            "indexed_images": info['indexed_images'],
            "reranker_weights": info['reranker_weights'],
            "default_settings": info['default_settings']
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
