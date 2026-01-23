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
from retriever import search_fashion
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

        # Extract colors
        detected_colors = []
        try:
            colors_result = detect_color(uploaded_image_path)
            if isinstance(colors_result, dict) and 'colors' in colors_result:
                detected_colors = [color['name'] for color in colors_result['colors'][:3]]  # Top 3 colors
        except Exception as e:
            print(f"   Color detection failed: {e}")

        # Extract garments
        detected_garments = []
        try:
            garments_result = detect_garments(uploaded_image_path)
            if isinstance(garments_result, list):
                detected_garments = garments_result[:3]  # Top 3 garments
        except Exception as e:
            print(f"   Garment detection failed: {e}")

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
        color_garment_pairs = []
        if detected_colors and detected_garments:
            for color in detected_colors[:2]:  # Limit to top 2 colors
                for garment in detected_garments[:2]:  # Limit to top 2 garments
                    color_garment_pairs.append(f"{color} {garment}")

        # Create image attributes in the format expected by the reranker
        image_attributes = {
            'colors': detected_colors,
            'garments': detected_garments,
            'color_garment_pairs': color_garment_pairs,
            'scenes': detected_scenes,
            'styles': detected_styles
        }

        # Get Fashion-CLIP embedding for initial retrieval
        query_embedding = get_fashion_embedding(uploaded_image_path)
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)

        # Use the full search pipeline
        from retriever.pipeline import FashionSearchEngine

        # Initialize search engine
        search_engine = FashionSearchEngine()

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
        print(f"🔍 Using synthetic query: '{synthetic_query}'")

        # Perform initial search using the full pipeline
        search_results = search_engine.search(
            query=synthetic_query,
            top_k_results=top_k_results * 2,  # Get more candidates for re-ranking
            include_explanations=False
        )

        # Now apply user-controlled re-ranking based on selected attributes
        print(f"🔄 Re-ranking with user weights: {attribute_weights}")

        # Use the FashionReRanker with custom weights based on user selection
        from retriever.reranker import FashionReRanker

        # Create custom weights based on user selection
        custom_weights = {
            'fashion': 0.0,  # Not used in re-ranking
            'color': 0.4 if attribute_weights.get('color', False) else 0.0,
            'garment': 0.4 if attribute_weights.get('garment', False) else 0.0,
            'color_garment_pairs': 0.5 if (attribute_weights.get('color', False) and attribute_weights.get('garment', False)) else 0.0,
            'scene': 0.3 if attribute_weights.get('scene', False) else 0.0,
            'style': 0.3 if attribute_weights.get('style', False) else 0.0
        }

        # Normalize weights so they sum to a reasonable value
        total_weight = sum(custom_weights.values())
        if total_weight > 0:
            for key in custom_weights:
                custom_weights[key] = custom_weights[key] / total_weight * 0.8  # Leave room for base similarity

        # Create reranker with custom weights
        custom_reranker = FashionReRanker(base_fashion_weight=0.0, dynamic_weighting=False)
        custom_reranker.weights = custom_weights

        # Re-rank using the extracted image attributes
        reranked_candidates = custom_reranker.rerank(
            query=synthetic_query,
            candidates=search_results['results'],
            query_attributes=image_attributes
        )

        final_results = reranked_candidates[:top_k_results]

        # Format for frontend (same as text search)
        formatted_results = []
        for rank, result in enumerate(final_results, 1):
            formatted_result = {
                'rank': rank,
                'image_name': result['image_name'],
                'image_path': result['image_path'],
                'similarity_score': round(result.get('rerank_score', 0.5), 3),
                'confidence_score': round(result.get('rerank_score', 0.5) * 100, 1),
                'detected_attributes': result.get('detected_attributes', {}),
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
