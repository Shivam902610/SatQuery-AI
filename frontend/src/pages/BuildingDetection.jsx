
import { useState } from "react";
import { detectBuildings } from "../services/api";

function BuildingDetection() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleImageChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!["image/png", "image/jpeg"].includes(file.type)) {
      setError("Please upload a PNG or JPG image.");
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
  };

  const handleDetection = async () => {
    if (!image) {
      setError("Please upload a satellite image first.");
      return;
    }

    try {
      setLoading(true);
      setError("");

      const data = await detectBuildings(image);
      setResult(data);
    } catch (err) {
      setError(err.message || "Building detection failed.");
    } finally {
      setLoading(false);
    }
  };

  const getValue = (...values) =>
    values.find((value) => value !== undefined && value !== null);

  const estimatedCount = result
    ? getValue(
        result.estimated_regions,
        result.estimated_building_count,
        result.region_count,
        result.estimated_count
      )
    : null;

  const buildingPixels = result
    ? getValue(result.building_pixels, result.building_pixel_count)
    : null;

  const buildingPercentage = result
    ? getValue(
        result.building_percentage,
        result.building_coverage,
        result.coverage_percentage
      )
    : null;

  const imageWidth = result
    ? getValue(result.width, result.image_width)
    : null;

  const imageHeight = result
    ? getValue(result.height, result.image_height)
    : null;

  const mask = result
    ? getValue(result.mask, result.mask_base64, result.building_mask)
    : null;

  const overlay = result
    ? getValue(result.overlay, result.overlay_base64, result.building_overlay)
    : null;

  const toImageSource = (value) => {
    if (!value) return null;
    if (value.startsWith("data:")) return value;
    return `data:image/png;base64,${value}`;
  };

  const downloadImage = (source, filename) => {
    if (!source) return;

    const link = document.createElement("a");
    link.href = source;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  return (
    <div className="overview-page building-page">
      <div className="page-heading building-page-heading">
        <div>
          <p className="eyebrow">AI WORKSPACE / BUILDING ANALYSIS</p>
          <h1>Building Detection</h1>
          <p>
            Detect building structures in satellite imagery using our
            fine-tuned deep learning model.
          </p>
        </div>

        <span className="building-model-tag">
          U-Net++ · EfficientNet-B4
        </span>
      </div>

      <section className="building-upload-panel">
        <div className="building-section-heading">
          <div>
            <h2>Upload Satellite Image</h2>
            <p>Select a satellite image to identify building regions.</p>
          </div>
        </div>

        <label className="building-upload-zone">
          {preview ? (
            <img
              src={preview}
              alt="Uploaded satellite preview"
              className="building-upload-preview"
            />
          ) : (
            <div className="building-upload-placeholder">
              <span className="building-upload-icon">＋</span>
              <strong>Choose a satellite image</strong>
              <span>PNG or JPG · Select an image from your device</span>
            </div>
          )}

          <input
            type="file"
            accept=".png,.jpg,.jpeg,image/png,image/jpeg"
            onChange={handleImageChange}
            hidden
          />
        </label>

        {image && (
          <div className="building-file-info">
            <span>{image.name}</span>
            <span>{(image.size / (1024 * 1024)).toFixed(2)} MB</span>
          </div>
        )}

        {error && <div className="building-error">{error}</div>}

        <button
          className="primary-button building-detect-button"
          onClick={handleDetection}
          disabled={!image || loading}
        >
          {loading ? "Detecting Buildings..." : "Run Building Detection"}
        </button>
      </section>

      {result && (
        <section className="building-results">
          <div className="building-section-heading">
            <div>
              <p className="eyebrow">ANALYSIS COMPLETE</p>
              <h2>Detection Results</h2>
              <p>Building regions identified in your satellite image.</p>
            </div>

            <span className="building-success-label">Completed</span>
          </div>

          <div className="building-stats-grid">
            <div className="building-stat-card">
              <span>Estimated Regions</span>
              <strong>{estimatedCount ?? "—"}</strong>
              <small>Connected detected regions</small>
            </div>

            <div className="building-stat-card">
              <span>Building Pixels</span>
              <strong>
                {buildingPixels != null
                  ? Number(buildingPixels).toLocaleString()
                  : "—"}
              </strong>
              <small>Pixels classified as buildings</small>
            </div>

            <div className="building-stat-card">
              <span>Building Coverage</span>
              <strong>
                {buildingPercentage != null
                  ? `${Number(buildingPercentage).toFixed(2)}%`
                  : "—"}
              </strong>
              <small>Percentage of image area</small>
            </div>

            <div className="building-stat-card">
              <span>Image Dimensions</span>
              <strong>
                {imageWidth != null && imageHeight != null
                  ? `${imageWidth} × ${imageHeight}`
                  : "—"}
              </strong>
              <small>Width × Height</small>
            </div>
          </div>

          <div className="building-image-results">
            <div className="building-result-card">
              <h3>Original Image</h3>
              <img src={preview} alt="Original satellite image" />
            </div>

            <div className="building-result-card">
              <h3>Building Mask</h3>
              {mask ? (
                <>
                  <img
                    src={toImageSource(mask)}
                    alt="Building detection mask"
                  />
                  <button
                    className="building-download-button"
                    onClick={() =>
                      downloadImage(
                        toImageSource(mask),
                        "building_mask.png"
                      )
                    }
                  >
                    Download Mask
                  </button>
                </>
              ) : (
                <p>Mask image was not returned by the server.</p>
              )}
            </div>

            <div className="building-result-card">
              <h3>Detection Overlay</h3>
              {overlay ? (
                <>
                  <img
                    src={toImageSource(overlay)}
                    alt="Building detection overlay"
                  />
                  <button
                    className="building-download-button"
                    onClick={() =>
                      downloadImage(
                        toImageSource(overlay),
                        "building_overlay.png"
                      )
                    }
                  >
                    Download Overlay
                  </button>
                </>
              ) : (
                <p>Overlay image was not returned by the server.</p>
              )}
            </div>
          </div>

          <div className="building-disclaimer">
            <strong>Interpretation Note</strong>
            <p>
              Estimated regions are connected components in the predicted
              mask, not guaranteed individual building counts. Adjacent
              buildings may be merged, and some building areas may be missed.
            </p>
          </div>
        </section>
      )}
    </div>
  );
}

export default BuildingDetection;
