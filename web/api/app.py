"""
Fashion Search API

FastAPI backend for the fashion search engine.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict, List, Any
import os
import base64
from PIL import Image
import io

# Import our search engine
import sys
import os
# Add project root to Python path and change working directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)
os.chdir(project_root)  # Change working directory to project root
from retriever import search_fashion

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

def image_to_base64(image_path: str) -> str:
    """Convert image to base64 string for frontend display."""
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
        # Get base64 encoded image
        image_b64 = image_to_base64(result['image_path'])

        formatted_result = {
            'rank': result['rank'],
            'image_name': result['image_name'],
            'image_path': result['image_path'],
            'image_base64': image_b64,
            'confidence_score': result['confidence_score'],
            'similarity_score': result['similarity_score'],
            'explanation': result.get('explanation', ''),
            'detected_attributes': result['detected_attributes'],
            'attribute_breakdown': result.get('attribute_breakdown', {}),
            'match_reasons': result.get('match_reasons', {})
        }

        formatted.append(formatted_result)

    return formatted

@app.post("/api/search", response_model=SearchResponse)
async def search_fashion_images(request: SearchRequest):
    """
    Search for fashion images based on natural language query.
    """
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        # Perform search using our engine
        search_response = search_fashion(
            query=request.query,
            top_k_results=request.top_k_results,
            include_explanations=request.include_explanations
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
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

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
