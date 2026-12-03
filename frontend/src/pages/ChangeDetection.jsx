
import { useState } from "react";
import {
  Upload,
  ImagePlus,
  ScanSearch,
  X,
  LoaderCircle,
  MoveHorizontal,
} from "lucide-react";
import { analyzeImages } from "../services/api";

export default function ChangeDetection() {
  const [imageA, setImageA] = useState(null);
  const [imageB, setImageB] = useState(null);
  const [previewA, setPreviewA] = useState(null);
  const [previewB, setPreviewB] = useState(null);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [comparisonPosition, setComparisonPosition] = useState(50);

  const handleUpload = (event, setImage, setPreview) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image.");
      event.target.value = "";
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
    event.target.value = "";
  };

  const removeImage = (setImage, setPreview) => {
    setImage(null);
    setPreview(null);
    setResult(null);
    setError("");
  };

  const handleAnalyze = async () => {
    if (!imageA || !imageB || !query.trim()) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await analyzeImages(imageA, imageB, query);
      setResult(data);
      setComparisonPosition(50);
    } catch (err) {
      setError(err.message || "Unable to connect to backend.");
    } finally {
      setLoading(false);
    }
  };

  const UploadCard = ({
    title,
    description,
    preview,
    setImage,
    setPreview,
  }) => (
    <div className="image-upload-card">
      <div className="upload-card-heading">
        <div>
          <h3>{title}</h3>
          <p>{description}</p>
        </div>
        <ImagePlus size={21} />
      </div>

      {preview ? (
        <div className="image-preview">
          <img src={preview} alt={title} />

          <button
            className="remove-image"
            onClick={() => removeImage(setImage, setPreview)}
            aria-label={`Remove ${title}`}
            type="button"
          >
            <X size={17} />
          </button>

          <span className="image-ready">Image uploaded</span>
        </div>
      ) : (
        <label className="upload-dropzone">
          <Upload size={27} />
          <strong>Choose satellite image</strong>
          <span>PNG, JPG or JPEG</span>

          <input
            type="file"
            accept="image/png,image/jpeg,image/jpg"
            onChange={(e) => handleUpload(e, setImage, setPreview)}
          />
        </label>
      )}
    </div>
  );

  return (
    <div className="change-page">
      <div className="page-heading">
        <div>
          <p className="eyebrow">WORKSPACE / CHANGE DETECTION</p>
          <h1>Satellite Change Detection</h1>
          <p>
            Compare two images and investigate geographical changes.
          </p>
        </div>
      </div>

      <div className="analysis-panel">
        <div className="panel-heading">
          <div>
            <span className="card-label">STEP 01</span>
            <h2>Upload satellite imagery</h2>
          </div>

          <span className="tag">Two-image analysis</span>
        </div>

        <div className="image-upload-grid">
          <UploadCard
            title="Earlier Image"
            description="Reference satellite image"
            preview={previewA}
            setImage={setImageA}
            setPreview={setPreviewA}
          />

          <UploadCard
            title="Later Image"
            description="Comparison satellite image"
            preview={previewB}
            setImage={setImageB}
            setPreview={setPreviewB}
          />
        </div>

        <div className="query-section">
          <span className="card-label">STEP 02</span>
          <h2>Ask a question</h2>
          <p>Enter your question in English, Hindi or Punjabi.</p>

          <textarea
            className="query-input"
            placeholder="Example: What changes occurred between these two satellite images?"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />

          <button
            className="primary-button analyze-action"
            disabled={!imageA || !imageB || !query.trim() || loading}
            onClick={handleAnalyze}
            type="button"
          >
            {loading ? (
              <>
                <LoaderCircle className="spin" size={19} />
                Analyzing imagery...
              </>
            ) : (
              <>
                <ScanSearch size={19} />
                Run Analysis
              </>
            )}
          </button>

          {error && <p className="error-message">{error}</p>}
        </div>
      </div>

      {result && (
        <section className="analysis-results">
          <div className="panel-heading">
            <div>
              <span className="card-label">STEP 03</span>
              <h2>Analysis Results</h2>
            </div>

            <span className="tag">Analysis complete</span>
          </div>

          <div className="result-stats">
            <div className="result-stat">
              <strong>{result.change_percentage}%</strong>
              <span>Detected change area</span>
            </div>

            <div className="result-stat">
              <strong>
                {Number(result.changed_pixels).toLocaleString()}
              </strong>
              <span>Changed pixels</span>
            </div>

            <div className="result-stat">
              <strong>{result.region_count}</strong>
              <span>Detected regions</span>
            </div>
          </div>

          <div className="result-summary">
            <h3>AI Analysis</h3>
            <p>{result.summary}</p>

            <p className="result-meta">
              Intent: {result.intent} · Confidence:{" "}
              {result.intent_confidence != null
                ? `${(result.intent_confidence * 100).toFixed(1)}%`
                : "Unavailable"}
            </p>
          </div>

          {/* Before / After Comparison */}
          <div className="comparison-section">
            <h3>
              <MoveHorizontal size={19} />
              Before / After Comparison
            </h3>

            <p>Drag the slider to compare both satellite images.</p>

            <div
              className="comparison-viewer"
              style={{
                position: "relative",
                width: "100%",
                maxWidth: "850px",
                height: "min(55vh, 420px)",
                margin: "20px auto 0",
                overflow: "hidden",
                borderRadius: "14px",
                background: "#080d18",
              }}
            >
              {/* Later image */}
              <img
                src={previewB}
                alt="Later satellite image"
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  objectFit: "contain",
                }}
              />

              {/* Earlier image */}
              <img
                src={previewA}
                alt="Earlier satellite image"
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  objectFit: "contain",
                  clipPath: `inset(0 ${100 - comparisonPosition}% 0 0)`,
                }}
              />

              {/* Earlier label */}
              <span
                style={{
                  position: "absolute",
                  top: "16px",
                  left: "16px",
                  padding: "8px 13px",
                  background: "rgba(5, 15, 25, 0.85)",
                  color: "#fff",
                  borderRadius: "7px",
                  fontSize: "13px",
                  fontWeight: 600,
                  zIndex: 2,
                }}
              >
                Earlier
              </span>

              {/* Later label */}
              <span
                style={{
                  position: "absolute",
                  top: "16px",
                  right: "16px",
                  padding: "8px 13px",
                  background: "rgba(5, 15, 25, 0.85)",
                  color: "#fff",
                  borderRadius: "7px",
                  fontSize: "13px",
                  fontWeight: 600,
                  zIndex: 2,
                }}
              >
                Later
              </span>

              {/* Slider divider */}
              <div
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: `${comparisonPosition}%`,
                  width: "3px",
                  background: "#35d6df",
                  transform: "translateX(-50%)",
                  pointerEvents: "none",
                  zIndex: 3,
                }}
              />

              {/* Slider handle */}
              <div
                style={{
                  position: "absolute",
                  top: "50%",
                  left: `${comparisonPosition}%`,
                  transform: "translate(-50%, -50%)",
                  width: "42px",
                  height: "42px",
                  borderRadius: "50%",
                  background: "#35d6df",
                  color: "#06121c",
                  display: "grid",
                  placeItems: "center",
                  pointerEvents: "none",
                  zIndex: 4,
                }}
              >
                <MoveHorizontal size={21} />
              </div>
            </div>

            {/* Slider control */}
            <input
              type="range"
              min="0"
              max="100"
              value={comparisonPosition}
              onChange={(e) =>
                setComparisonPosition(Number(e.target.value))
              }
              aria-label="Before and after comparison position"
              style={{
                display: "block",
                width: "100%",
                maxWidth: "850px",
                margin: "18px auto 0",
                accentColor: "#35d6df",
                cursor: "ew-resize",
              }}
            />
          </div>

          {/* Model outputs */}
          <div className="result-images">
            <div>
              <h3>Predicted Change Map</h3>
              <img
                src={`data:image/png;base64,${result.change_map}`}
                alt="Predicted change map"
              />
            </div>

            <div>
              <h3>Change Overlay</h3>
              <img
                src={`data:image/png;base64,${result.overlay}`}
                alt="Change overlay"
              />
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
