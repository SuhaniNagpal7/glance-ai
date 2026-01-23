import React, { useState, useRef, useEffect } from 'react';
import './App.css';

function App() {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [searchMode, setSearchMode] = useState('text'); // 'text' or 'image'
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [attributeWeights, setAttributeWeights] = useState({
    color: true,
    garment: true,
    scene: false,
    style: false
  });
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const dropdownRef = useRef(null);

  const handleImageSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedImage(file);
      setSearchMode('image');
      setQuery(''); // Clear text query when image is selected

      // Create image preview
      const reader = new FileReader();
      reader.onload = (e) => setImagePreview(e.target.result);
      reader.readAsDataURL(file);
    }
  };

  const handleSearch = async (e) => {
    e.preventDefault();

    // Check if we have either text query or selected image
    if (searchMode === 'text' && !query.trim()) return;
    if (searchMode === 'image' && !selectedImage) return;

    setLoading(true);
    setError('');
    setResults([]);

    try {
      let response;

      if (searchMode === 'text') {
        // Text search
        response = await fetch('http://localhost:8000/api/search', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            query: query,
            top_k_results: 12,
            include_explanations: true
          }),
        });
      } else {
        // Image search
        const formData = new FormData();
        formData.append('file', selectedImage);
        formData.append('top_k_results', '12');
        formData.append('attribute_weights', JSON.stringify(attributeWeights));

        response = await fetch('http://localhost:8000/api/search-by-image', {
          method: 'POST',
          body: formData,
        });
      }

      if (!response.ok) {
        throw new Error(`Search failed: ${response.statusText}`);
      }

      const data = await response.json();
      setResults(data.results);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const clearImage = () => {
    setSelectedImage(null);
    setImagePreview(null);
    setSearchMode('text');
    setResults([]);
    setError('');
  };

  const handleAttributeChange = (attribute, checked) => {
    setAttributeWeights(prev => ({
      ...prev,
      [attribute]: checked
    }));
  };

  const getPriorityDisplayText = () => {
    const selected = Object.entries(attributeWeights)
      .filter(([_, value]) => value)
      .map(([key]) => {
        const labels = {
          color: 'Color',
          garment: 'Garment',
          scene: 'Scene',
          style: 'Style'
        };
        return labels[key];
      });
    
    if (selected.length === 0) return 'Select attributes';
    if (selected.length === 1) return selected[0];
    if (selected.length === 2) return `${selected[0]} and ${selected[1]}`;
    return `${selected.slice(0, -1).join(', ')} and ${selected[selected.length - 1]}`;
  };

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (event) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) {
        setDropdownOpen(false);
      }
    };

    if (dropdownOpen) {
      document.addEventListener('mousedown', handleClickOutside);
    }

    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
    };
  }, [dropdownOpen]);

  return (
    <div className="App">
      <header className="App-header">
        <div className="header-content">
          <h1>Fashion Search</h1>
          <p className="subtitle">
            Find fashion items with AI-powered visual search
          </p>

          <section className="search-section">
        <form onSubmit={handleSearch} className="search-form">
          <div className="search-container">
            {searchMode === 'text' ? (
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Describe what you're looking for... (e.g., 'red dress', 'blue shirt', 'casual wear')"
                className="search-input"
                disabled={loading}
              />
            ) : (
              <div className="image-search-container">
                {imagePreview ? (
                  <div className="image-preview">
                    <img src={imagePreview} alt="Selected" className="preview-image" />
                    <button type="button" onClick={clearImage} className="clear-image-btn">
                      ✕
                    </button>
                  </div>
                ) : (
                  <div className="image-placeholder">
                    <span>Click icon to upload image</span>
                  </div>
                )}

                {/* Attribute Selection - only show when image is selected */}
                {selectedImage && (
                  <div className="attribute-selector" ref={dropdownRef}>
                    <label className="priority-label">
                      Prioritize by:
                    </label>
                    <div className="custom-dropdown">
                      <button
                        type="button"
                        className="dropdown-trigger"
                        onClick={() => setDropdownOpen(!dropdownOpen)}
                      >
                        <span className="dropdown-text">{getPriorityDisplayText()}</span>
                        <svg 
                          className={`dropdown-arrow ${dropdownOpen ? 'open' : ''}`}
                          fill="none" 
                          stroke="currentColor" 
                          viewBox="0 0 24 24"
                        >
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                        </svg>
                      </button>
                      {dropdownOpen && (
                        <div className="dropdown-menu">
                          <label className="dropdown-option">
                            <input
                              type="checkbox"
                              checked={attributeWeights.color}
                              onChange={(e) => handleAttributeChange('color', e.target.checked)}
                            />
                            <span className="checkmark"></span>
                            <span>Color</span>
                          </label>
                          <label className="dropdown-option">
                            <input
                              type="checkbox"
                              checked={attributeWeights.garment}
                              onChange={(e) => handleAttributeChange('garment', e.target.checked)}
                            />
                            <span className="checkmark"></span>
                            <span>Garment</span>
                          </label>
                          <label className="dropdown-option">
                            <input
                              type="checkbox"
                              checked={attributeWeights.scene}
                              onChange={(e) => handleAttributeChange('scene', e.target.checked)}
                            />
                            <span className="checkmark"></span>
                            <span>Scene</span>
                          </label>
                          <label className="dropdown-option">
                            <input
                              type="checkbox"
                              checked={attributeWeights.style}
                              onChange={(e) => handleAttributeChange('style', e.target.checked)}
                            />
                            <span className="checkmark"></span>
                            <span>Style</span>
                          </label>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Hidden file input */}
            <input
              type="file"
              accept="image/*"
              onChange={handleImageSelect}
              style={{ display: 'none' }}
              id="image-upload"
            />

            {/* Image upload icon */}
            <button
              type="button"
              onClick={() => document.getElementById('image-upload').click()}
              className={`upload-icon-btn ${searchMode === 'image' ? 'active' : ''}`}
              title="Upload image for visual search"
            >
              <svg fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
            </button>

            <button
              type="submit"
              className="search-button"
              disabled={loading || (searchMode === 'text' && !query.trim()) || (searchMode === 'image' && !selectedImage)}
            >
                  {loading ? (
                    <div className="loading-spinner"></div>
                  ) : (
                    <>
                      <svg className="search-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                      </svg>
                      {searchMode === 'text' ? 'Search' : 'Find Similar'}
                    </>
                  )}
            </button>
          </div>
        </form>

        {error && (
              <div className="status-message error-message">
                {error}
          </div>
        )}

        {results.length > 0 && (
          <div className="results-summary">
                {results.length} result{results.length !== 1 ? 's' : ''} found
          </div>
        )}
          </section>
        </div>
      </header>

      <main className="results-section">
        <div className="results-container">
        {results.map((result) => (
          <div key={result.rank} className="result-card">
              <img
                src={result.image_base64}
                alt={result.image_name}
                className="result-image"
                loading="lazy"
              />
            </div>
          ))}
          </div>
      </main>
    </div>
  );
}

export default App;
