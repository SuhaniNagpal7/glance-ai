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

def search_by_image(uploaded_image_path: str, top_k_results: int = 12) -> Dict[str, Any]:
    """
    Search for similar fashion images using an uploaded image.

    Args:
        uploaded_image_path: Path to the uploaded image file
        top_k_results: Number of similar results to return

    Returns:
        Search results with similar fashion images
    """
    try:
        # Extract Fashion-CLIP embedding from uploaded image
        query_embedding = get_fashion_embedding(uploaded_image_path)
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)

        # Import here to avoid circular imports
        from retriever.retriever import get_retriever

        # Get retriever (this uses fashion.index which is Fashion-CLIP based)
        retriever = get_retriever()

        # For image search, we'll do a simpler approach:
        # Use the retriever to find similar images, but since it expects text queries,
        # we'll directly use the FAISS index for pure similarity search

        # Load the fashion index directly for pure Fashion-CLIP similarity
        import faiss
        import json

        fashion_index_path = "data/processed/fashion.index"
        metadata_path = "data/processed/metadata.json"

        if not os.path.exists(fashion_index_path):
            raise HTTPException(status_code=500, detail="Fashion-CLIP index not found")

        # Load index and metadata
        index = faiss.read_index(fashion_index_path)
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        # Search for similar images
        distances, indices = index.search(query_embedding, min(top_k_results * 2, len(metadata)))

        # Format results
        results = []
        image_keys = list(metadata.keys())

        for rank, (idx, distance) in enumerate(zip(indices[0], distances[0]), 1):
            if idx == -1 or rank > top_k_results:
                continue

            image_key = image_keys[idx]
            image_data = metadata[image_key]

            # Convert L2 distance to similarity score
            similarity = 1.0 / (1.0 + distance)

            result = {
                'rank': rank,
                'image_name': image_key,
                'image_path': image_data['image_path'],
                'similarity_score': round(float(similarity), 3),
                'confidence_score': round(float(similarity * 100), 1),
                'detected_attributes': {
                    'garments': image_data.get('garments', []),
                    'colors': image_data.get('all_colors', []),
                    'total_garments': len(image_data.get('garments', [])),
                    'total_colors': len(image_data.get('all_colors', []))
                }
            }

            results.append(result)

        return {
            'query_type': 'image',
            'uploaded_image': os.path.basename(uploaded_image_path),
            'total_results': len(results),
            'results': results,
            'search_metadata': {
                'similarity_method': 'Fashion-CLIP embedding similarity',
                'embedding_dimension': 512,
                'index_type': 'fashion.index'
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
    top_k_results: int = Form(12, description="Number of similar results to return")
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
            # Perform image-based search
            print(f"🔍 Processing uploaded image: {file.filename}")
            search_response = search_by_image(temp_file_path, top_k_results=top_k_results)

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
