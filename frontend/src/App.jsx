
import { useState } from "react";
import "./App.css";

function App() {
  const [imageA, setImageA] = useState(null);
  const [imageB, setImageB] = useState(null);
  const [query, setQuery] = useState("");

  const handleUpload = (event, setter) => {
    const file = event.target.files?.[0];
    if (file) setter(URL.createObjectURL(file));
  };

  return (
    <div className="app">
      <nav className="navbar">
        <div className="brand">
          <span className="brand-icon">✦</span>
          SATQUERY <span>AI</span>
        </div>
        <div className="nav-status">
          <span className="status-dot"></span>
          Prototype
        </div>
      </nav>

      <main className="main">
        <section className="hero">
          <p className="eyebrow">MULTIMODAL REMOTE SENSING</p>
          <h1>Understand Earth.<br /><span>Through conversation.</span></h1>
          <p className="subtitle">
            Upload satellite imagery, explore geographical changes,
            and ask questions in natural language.
          </p>
        </section>

        <section className="workspace">
          <div className="section-heading">
            <div>
              <p className="eyebrow">01 / IMAGE INPUT</p>
              <h2>Satellite imagery</h2>
            </div>
            <span className="tag">Two-image analysis</span>
          </div>

          <div className="upload-grid">
            <label className="upload-card">
              {imageA ? (
                <img src={imageA} alt="First satellite image" />
              ) : (
                <div className="upload-placeholder">
                  <span className="upload-icon">＋</span>
                  <strong>First image</strong>
                  <span>Upload earlier satellite image</span>
                </div>
              )}
              <input
                type="file"
                accept="image/*"
                onChange={(e) => handleUpload(e, setImageA)}
              />
            </label>

            <label className="upload-card">
              {imageB ? (
                <img src={imageB} alt="Second satellite image" />
              ) : (
                <div className="upload-placeholder">
                  <span className="upload-icon">＋</span>
                  <strong>Second image</strong>
                  <span>Upload later satellite image</span>
                </div>
              )}
              <input
                type="file"
                accept="image/*"
                onChange={(e) => handleUpload(e, setImageB)}
              />
            </label>
          </div>

          <div className="section-heading query-heading">
            <div>
              <p className="eyebrow">02 / NATURAL LANGUAGE</p>
              <h2>Ask SatQuery</h2>
            </div>
          </div>

          <textarea
            className="query-input"
            placeholder="Example: Compare these images. What geographical changes can you identify?"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />

          <button
            className="analyze-button"
            disabled={!imageA || !imageB || !query.trim()}
            onClick={() =>
              alert("The AI analysis backend is under development.")
            }
          >
            Analyze imagery <span>→</span>
          </button>

          <p className="disclaimer">
            Prototype interface · AI analysis integration in progress
          </p>
        </section>

        <footer>
          <span>SATQUERY AI</span>
          <span>Making satellite imagery understandable.</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
