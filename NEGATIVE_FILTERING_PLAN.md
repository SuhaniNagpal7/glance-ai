# Negative Attribute Filtering - Implementation Plan

## 🎯 Feature Overview
Allow users to exclude unwanted attributes from search results using negative keywords like "not", "no", "without", "except", etc.

**Example Queries:**
- "red dress not formal" → Find red dresses, exclude formal styles
- "blue shirt no tie" → Find blue shirts, exclude items with ties
- "casual outfit without jeans" → Casual outfits, exclude jeans
- "black shoes not heels" → Black shoes, exclude heels

---

## 📋 Phase 1: Query Processing Enhancement

### 1.1 Update QueryAttributes Dataclass
**File:** `retriever/query_processor.py`

**Changes:**
- Add new fields to `QueryAttributes`:
  ```python
  excluded_colors: List[str]
  excluded_garments: List[str]
  excluded_scenes: List[str]
  excluded_styles: List[str]
  excluded_color_garment_pairs: List[Dict[str, str]]
  ```

### 1.2 Negative Keyword Detection
**File:** `retriever/query_processor.py`

**Implementation:**
- Create `_detect_negative_sections()` method
- Detect negative keywords: `["not", "no", "without", "except", "excluding", "avoid", "minus"]`
- Split query into positive and negative sections
- Example: `"red dress not formal"` → positive: `"red dress"`, negative: `"formal"`

### 1.3 Negative Attribute Extraction
**File:** `retriever/query_processor.py`

**New Methods:**
- `_extract_excluded_colors(query: str) -> List[str]`
- `_extract_excluded_garments(query: str) -> List[str]`
- `_extract_excluded_scenes(query: str) -> List[str]`
- `_extract_excluded_styles(query: str) -> List[str]`
- `_extract_excluded_color_garment_pairs(query: str) -> List[Dict]`

**Logic:**
- Extract attributes from negative sections only
- Use same vocabulary matching as positive extraction
- Handle compound negatives: "not red or blue" → exclude both

### 1.4 Update process_query() Method
**File:** `retriever/query_processor.py`

**Changes:**
- Call negative extraction methods
- Populate excluded fields in `QueryAttributes`
- Ensure positive and negative attributes don't conflict

---

## 📋 Phase 2: Backend Filtering Logic

### 2.1 Update Reranker
**File:** `retriever/reranker.py`

**New Method:**
```python
def _apply_negative_filters(self, candidates: List[Dict], excluded_attributes: Dict) -> List[Dict]:
    """
    Filter out candidates matching excluded attributes.
    
    Args:
        candidates: List of candidate results
        excluded_attributes: Dict with excluded_colors, excluded_garments, etc.
    
    Returns:
        Filtered candidates list
    """
```

**Filtering Logic:**
- For each candidate, check if it matches ANY excluded attribute
- Match criteria:
  - **Excluded colors**: Remove if candidate has matching colors
  - **Excluded garments**: Remove if candidate has matching garments
  - **Excluded scenes**: Remove if candidate matches scene
  - **Excluded styles**: Remove if candidate matches style
  - **Excluded pairs**: Remove if candidate has exact color-garment combination
- Use fuzzy matching for synonyms (e.g., "t-shirt" = "tshirt")

### 2.2 Update rerank() Method
**File:** `retriever/reranker.py`

**Changes:**
- Accept `excluded_attributes` parameter
- Apply negative filters BEFORE re-ranking
- Filter early to improve performance

### 2.3 Update Pipeline
**File:** `retriever/pipeline.py`

**Changes:**
- Pass excluded attributes from `QueryAttributes` to reranker
- Ensure filtering happens in correct order:
  1. Initial retrieval (Fashion-CLIP)
  2. **Negative filtering** ← NEW
  3. Re-ranking
  4. Final results

---

## 📋 Phase 3: Frontend UI Enhancement

### 3.1 Display Excluded Attributes
**File:** `web/frontend/src/App.js`

**New State:**
```javascript
const [excludedAttributes, setExcludedAttributes] = useState({
  colors: [],
  garments: [],
  scenes: [],
  styles: []
});
```

**UI Component:**
- Show excluded attributes as removable tags/badges
- Display below search input when negative filters detected
- Example: `[✕ red] [✕ formal]` (click to remove exclusion)

### 3.2 Visual Feedback
**File:** `web/frontend/src/App.css`

**New Styles:**
- `.excluded-attribute-tag` - Styled badge for excluded attributes
- `.excluded-attribute-remove` - Remove button styling
- Visual distinction (e.g., red border, strikethrough text)

### 3.3 Query Input Helper
**File:** `web/frontend/src/App.js`

**Enhancement:**
- Add placeholder text hint: `"Try: 'red dress not formal' or 'casual outfit without jeans'"`
- Show examples of negative filtering syntax

---

## 📋 Phase 4: API Integration

### 4.1 Update Search Endpoint
**File:** `web/api/app.py`

**Changes:**
- Ensure `QueryAttributes` with excluded fields are passed through
- Update response to include excluded attributes info
- Add metadata: `"excluded_attributes": {...}` in response

### 4.2 Image Search Integration
**File:** `web/api/app.py`

**Enhancement:**
- Support negative filters for image search too
- Allow users to exclude attributes even when searching by image
- Example: Upload image + exclude "formal" style

---

## 📋 Phase 5: Testing & Edge Cases

### 5.1 Test Cases

**Basic Negative Filtering:**
- ✅ "red dress not formal" → Should exclude formal dresses
- ✅ "blue shirt no tie" → Should exclude shirts with ties
- ✅ "casual outfit without jeans" → Should exclude jeans

**Complex Queries:**
- ✅ "red or blue dress not formal" → Include red/blue, exclude formal
- ✅ "casual shirt not red not blue" → Casual shirts, exclude red and blue
- ✅ "black shoes not heels not boots" → Multiple exclusions

**Edge Cases:**
- ✅ "red not red" → Should handle gracefully (conflicting query)
- ✅ "dress not" → Should handle incomplete negative
- ✅ "not dress" → Should handle negative-only query
- ✅ Empty excluded attributes → Should work normally

### 5.2 Performance Considerations
- Negative filtering should be fast (O(n) where n = candidates)
- Consider caching excluded attribute matching logic
- Ensure filtering doesn't significantly slow down search

---

## 📋 Phase 6: Documentation & Examples

### 6.1 Update README
**File:** `README.md`

**Add Section:**
```markdown
## Negative Filtering

Use negative keywords to exclude unwanted attributes:

- **Keywords**: `not`, `no`, `without`, `except`, `excluding`, `avoid`
- **Examples**:
  - "red dress not formal" → Excludes formal styles
  - "blue shirt no tie" → Excludes items with ties
  - "casual outfit without jeans" → Excludes jeans
```

### 6.2 API Documentation
**File:** `web/api/app.py`

**Update:**
- Document excluded attributes in response schema
- Add examples in docstrings

---

## 🎯 Implementation Order

1. **Phase 1** - Query Processing (Foundation)
2. **Phase 2** - Backend Filtering (Core Logic)
3. **Phase 3** - Frontend UI (User Experience)
4. **Phase 4** - API Integration (Connect Everything)
5. **Phase 5** - Testing (Quality Assurance)
6. **Phase 6** - Documentation (Polish)

---

## 🔍 Technical Considerations

### Negative Keyword Patterns
```python
NEGATIVE_KEYWORDS = [
    "not", "no", "without", "except", "excluding", 
    "avoid", "minus", "excluding", "but not"
]

# Pattern matching:
# - "not X" → exclude X
# - "no X" → exclude X  
# - "without X" → exclude X
# - "X except Y" → include X, exclude Y
```

### Matching Strategy
- **Exact match**: Primary method
- **Synonym matching**: Use vocabulary for variations
- **Fuzzy matching**: Handle typos/misspellings (optional)
- **Case insensitive**: Normalize to lowercase

### Performance Optimization
- Filter early in pipeline (before expensive re-ranking)
- Use set operations for fast lookups
- Cache vocabulary lookups

---

## ✅ Success Criteria

1. ✅ Users can exclude attributes using natural language
2. ✅ Excluded items are removed from results
3. ✅ UI clearly shows what's being excluded
4. ✅ Works for both text and image search
5. ✅ Handles edge cases gracefully
6. ✅ No significant performance impact

---

## 🚀 Ready to Implement!

This plan provides a complete roadmap for adding negative attribute filtering to your fashion search system. Each phase builds on the previous one, ensuring a robust and user-friendly feature.

