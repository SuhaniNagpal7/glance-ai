import React, { useState } from 'react';
import './App.css';

function App() {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setError('');
    setResults([]);

    try {
      const response = await fetch('http://localhost:8000/api/search', {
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
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Describe what you're looking for... (e.g., 'red dress', 'blue shirt', 'casual wear')"
                  className="search-input"
                  disabled={loading}
                />
                <button
                  type="submit"
                  className="search-button"
                  disabled={loading || !query.trim()}
                >
                  {loading ? (
                    <div className="loading-spinner"></div>
                  ) : (
                    <>
                      <svg className="search-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                      </svg>
                      Search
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
