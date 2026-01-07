# Fashion Search System

A multimodal fashion image retrieval system that combines computer vision, natural language processing, and vector similarity search to enable semantic fashion queries.

## 🏗️ Architecture

### Core Components

```
data/                           # Dataset processing
├── download_fashionpedia.py   # Dataset acquisition
├── select_dataset.py         # Image selection (800 diverse images)
└── raw_images/               # Selected fashion images

indexer/                       # Feature extraction pipeline
├── attributes/               # Attribute extraction services
│   ├── clip_embedder.py     # Fashion-CLIP embeddings
│   ├── color_detector.py    # Color detection (ResNet + K-means)
│   ├── garment_embedder.py  # Garment detection (Grounding DINO)
│   ├── scene_classifier.py  # Scene embeddings (CLIP)
│   └── style_embedder.py    # Style embeddings (CLIP)
└── index_images.py          # Main indexing pipeline

retriever/                     # Search and retrieval
├── retriever.py             # FAISS-based initial retrieval
├── reranker.py              # Multi-attribute re-ranking
├── pipeline.py              # Search pipeline orchestration
└── results.py               # Result formatting

web/                          # Web interface
├── api/app.py               # FastAPI backend
└── frontend/                # React frontend
    └── src/App.js           # Search interface

data/processed/               # Indexed data
├── unified_embeddings.npy   # 1536-dim embeddings (512×3)
├── metadata.json            # Image metadata
└── unified.index           # FAISS vector index
```

## 🔬 Technical Approach

### 1. Dataset Selection
- **Source**: Fashionpedia dataset (annotations + images)
- **Selection Criteria**: 800 images across 3 axes
  - **Environment**: Office, urban streets, parks, home settings
  - **Clothing Types**: Formal, casual, outerwear
  - **Color Theory**: Diverse color palette coverage
- **Result**: Balanced dataset for comprehensive fashion representation

### 2. Multimodal Feature Extraction

#### Vision Models Used:
- **Fashion-CLIP** (512-dim): General fashion understanding
- **Grounding DINO**: Zero-shot garment detection
- **ResNet18 + K-means**: Dominant color extraction in LAB space
- **CLIP Style Classifier** (512-dim): Style embeddings
- **CLIP Scene Classifier** (512-dim): Context embeddings

#### Unified Embedding (1536-dim):
```
[ Fashion-CLIP (512) | Style (512) | Scene (512) ]
```

### 3. Retrieval Pipeline

#### Phase 1: Initial Retrieval
- Query → Unified embedding (1536-dim)
- FAISS similarity search → Top 100 candidates
- Cosine similarity on concatenated embeddings

#### Phase 2: Multi-Attribute Re-ranking
**Weights**: Fashion-CLIP (40%), Color (20%), Garment (15%), Scene (15%), Style (10%)

Re-ranking scores combine:
- **Fashion-CLIP similarity** (0-1)
- **Color matching** (0-1) - semantic color similarity
- **Garment matching** (0-1) - garment type matching
- **Scene similarity** (0-1) - embedding-based scene matching
- **Style similarity** (0-1) - embedding-based style matching

#### Phase 3: Result Formatting
- Natural language explanations
- Confidence scores
- Attribute breakdowns
- Base64-encoded images for web display

### 4. Query Processing

#### Attribute Extraction:
- **Color vocabulary**: 60+ colors with synonyms (e.g., "bright yellow", "crimson")
- **Garment vocabulary**: 13 categories with variations (e.g., "t-shirt", "jacket", "coat")
- **Simple rule-based extraction** (production would use LLM)

## 🛠️ Installation & Usage

### Prerequisites
```bash
pip install -r requirements.txt
```

### Step 1: Data Preparation
```bash
# Download and select 800 diverse fashion images
python data/download_fashionpedia.py
python data/select_dataset.py
```

### Step 2: Feature Extraction & Indexing
```bash
# Extract features and build search index
python indexer/index_images.py data/raw_images data/processed --batch-size 32 --workers 3
```

### Step 3: Vector Store Building
```bash
# Build FAISS index
python -m indexer.vector_store data/processed --type seperate
```

### Step 4: Web Interface
```bash
# Start FastAPI backend
cd web/api && python app.py

# Start React frontend (separate terminal)
cd web/frontend && npm start
```

## 🔍 API Usage

### Search Endpoint
```python
from retriever import search_fashion

results = search_fashion(
    query="casual weekend outfit for city walk",
    top_k_results=10,
    include_explanations=True
)
```

### Response Format
```json
{
  "query": "casual weekend outfit for city walk",
  "total_results": 10,
  "results": [
    {
      "rank": 1,
      "image_name": "image.jpg",
      "confidence_score": 85.2,
      "detected_attributes": {
        "garments": ["jacket", "shirt"],
        "colors": ["blue", "white"],
        "total_garments": 3,
        "total_colors": 4
      },
      "explanation": "Good match! This image contains jacket and shirt...",
      "attribute_breakdown": {
        "fashion": 0.823,
        "color": 0.450,
        "garment": 0.667,
        "scene": 0.234,
        "style": 0.789
      }
    }
  ]
}
```

## 🎨 Key Innovations

### 1. Unified Multimodal Embeddings
- Single 1536-dim vector combines fashion, style, and scene understanding
- Enables cross-modal similarity search
- Balances semantic and visual matching

### 2. Weighted Multi-Attribute Fusion
- Dynamic re-ranking based on query type
- Color and garment matching for specific queries
- Style and scene matching for contextual queries
- Learned weights optimized for fashion domain

### 3. Zero-Shot Garment Detection
- Grounding DINO enables open-ended fashion queries
- No predefined garment categories required
- Robust to fashion vocabulary variations

### 4. Robust Color Detection Pipeline
- LAB color space for perceptual uniformity
- K-means clustering with saturation weighting
- 60+ named colors with synonym handling

## 📊 Dataset Statistics

- **Images**: 800 diverse fashion photos
- **Embedding dimensions**: 1536 (unified)
- **Index size**: ~4.6 MB FAISS index
- **Average garments per image**: 3-5
- **Color diversity**: 60+ detected colors
- **Scene coverage**: Office, urban, park, home settings

## 🔮 Future Improvements

- **LLM-powered query parsing** for better attribute extraction
- **Fine-tuning** on fashion-specific datasets
- **Interactive relevance feedback** for query refinement
- **Fashion-specific CLIP models** for improved embeddings
- **Temporal fashion trends** integration
- **User preference learning** for personalized results

## 📝 Implementation Notes

### Thread Safety
- Singleton pattern for model instances
- Threading locks for concurrent inference
- Process-safe batch processing

### Memory Management
- Lazy model loading
- Batch processing to control memory usage
- Automatic garbage collection

### Error Handling
- Graceful fallbacks for failed extractions
- Zero-vector defaults for missing embeddings
- Comprehensive logging and debugging

### Scalability
- Batch processing for large datasets
- Parallel processing for CPU-bound tasks
- Streaming processing for memory efficiency

---

**Built with**: PyTorch, Transformers, CLIP, FAISS, Grounding DINO, React, FastAPI

**Dataset**: Fashionpedia (CVDF Foundation)
