
import { useState } from "react";
import { detectBuildingChanges } from "../services/api";

function BuildingChangeDetection() {
  const [imageBefore, setImageBefore] = useState(null);
  const [imageAfter, setImageAfter] = useState(null);

  const [previewBefore, setPreviewBefore] = useState("");
  const [previewAfter, setPreviewAfter] = useState("");

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleImageChange = (event, type) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!["image/png", "image/jpeg"].includes(file.type)) {
      setError("Please upload PNG or JPG images.");
      return;
    }

    const preview = URL.createObjectURL(file);

    if (type === "before") {
      setImageBefore(file);
      setPreviewBefore(preview);
    } else {
      setImageAfter(file);
      setPreviewAfter(preview);
    }

    setResult(null);
    setError("");
  };

  const handleComparison = async () => {
    if (!imageBefore || !imageAfter) {
      setError("Please upload both satellite images.");
      return;
    }

    try {
      setLoading(true);
      setError("");

      const data = await detectBuildingChanges(
        imageBefore,
        imageAfter
      );

      setResult(data);
    } catch (err) {
      setError(err.message || "Building comparison failed.");
    } finally {
      setLoading(false);
    }
  };

  const toImageSource = (value) => {
    if (!value) return null;
    if (value.startsWith("data:")) return value;
    return `data:image/png;base64,${value}`;
  };

  const downloadImage = (value, filename) => {
    const source = toImageSource(value);
    if (!source) return;

    const link = document.createElement("a");
    link.href = source;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  const formatNumber = (value) =>
    value != null ? Number(value).toLocaleString() : "—";

  const ImageUpload = ({ title, subtitle, preview, onChange }) => (
    <div className="building-upload-card">
      <div className="building-section-heading">
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
      </div>

      <label className="building-upload-zone">
        {preview ? (
          <img
            src={preview}
            alt={title}
            className="building-upload-preview"
          />
        ) : (
          <div className="building-upload-placeholder">
            <span className="building-upload-icon">＋</span>
            <strong>Choose satellite image</strong>
            <span>PNG or JPG</span>
          </div>
        )}

        <input
          type="file"
          accept=".png,.jpg,.jpeg,image/png,image/jpeg"
          onChange={onChange}
          hidden
        />
      </label>
    </div>
  );

  return (
    <div className="overview-page building-page">
      <div className="page-heading building-page-heading">
        <div>
          <p className="eyebrow">
            AI WORKSPACE / TEMPORAL BUILDING ANALYSIS
          </p>
          <h1>Building Change Detection</h1>
          <p>
            Compare satellite imagery from two dates to identify
            candidate new construction and demolition.
          </p>
        </div>

        <span className="building-model-tag">
          U-Net++ · EfficientNet-B4
        </span>
      </div>

      <section className="building-upload-panel">
        <div className="building-section-heading">
          <div>
            <h2>Satellite Image Comparison</h2>
            <p>
              Upload images of the same geographical area from two dates.
            </p>
          </div>
        </div>

        <div className="building-comparison-upload-grid">
          <ImageUpload
            title="Earlier Image"
            subtitle="Before"
            preview={previewBefore}
            onChange={(event) => handleImageChange(event, "before")}
          />

          <ImageUpload
            title="Later Image"
            subtitle="After"
            preview={previewAfter}
            onChange={(event) => handleImageChange(event, "after")}
          />
        </div>

        <p className="building-comparison-hint">
          Both images must have identical dimensions and be spatially
          aligned. Use the same area and comparable image conditions.
        </p>

        {error && <div className="building-error">{error}</div>}

        <button
          className="primary-button building-detect-button"
          onClick={handleComparison}
          disabled={!imageBefore || !imageAfter || loading}
        >
          {loading ? "Comparing Buildings..." : "Compare Building Changes"}
        </button>
      </section>

      {result && (
        <section className="building-results">
          <div className="building-section-heading">
            <div>
              <p className="eyebrow">ANALYSIS COMPLETE</p>
              <h2>Building Change Results</h2>
              <p>Predicted differences between the two image dates.</p>
            </div>

            <span className="building-success-label">Completed</span>
          </div>

          <div className="building-stats-grid">
            <div className="building-stat-card">
              <span>New Building Regions</span>
              <strong>{formatNumber(result.new_building_regions)}</strong>
              <small>Candidate new construction</small>
            </div>

            <div className="building-stat-card">
              <span>Demolished Regions</span>
              <strong>{formatNumber(result.demolished_building_regions)}</strong>
              <small>Candidate demolition</small>
            </div>

            <div className="building-stat-card">
              <span>New Building Coverage</span>
              <strong>{result.new_building_percentage ?? "—"}%</strong>
              <small>Percentage of image area</small>
            </div>

            <div className="building-stat-card">
              <span>Demolished Coverage</span>
              <strong>{result.demolished_building_percentage ?? "—"}%</strong>
              <small>Percentage of image area</small>
            </div>

            <div className="building-stat-card">
              <span>Earlier Building Pixels</span>
              <strong>{formatNumber(result.before_building_pixels)}</strong>
              <small>Earlier segmentation</small>
            </div>

            <div className="building-stat-card">
              <span>Later Building Pixels</span>
              <strong>{formatNumber(result.after_building_pixels)}</strong>
              <small>Later segmentation</small>
            </div>

            <div className="building-stat-card">
              <span>Net Pixel Change</span>
              <strong>
                {formatNumber(result.net_building_pixel_change)}
              </strong>
              <small>New minus demolished pixels</small>
            </div>
          </div>

          <div className="building-image-results">
            <div className="building-result-card">
              <h3>Earlier Building Mask</h3>
              <img
                src={toImageSource(result.before_mask)}
                alt="Earlier building mask"
              />
              <button
                className="building-download-button"
                onClick={() =>
                  downloadImage(result.before_mask, "before_mask.png")
                }
              >
                Download Mask
              </button>
            </div>

            <div className="building-result-card">
              <h3>Later Building Mask</h3>
              <img
                src={toImageSource(result.after_mask)}
                alt="Later building mask"
              />
              <button
                className="building-download-button"
                onClick={() =>
                  downloadImage(result.after_mask, "after_mask.png")
                }
              >
                Download Mask
              </button>
            </div>

            <div className="building-result-card">
              <h3>Building Change Map</h3>
              <img
                src={toImageSource(result.change_map)}
                alt="Building change map"
              />
              <button
                className="building-download-button"
                onClick={() =>
                  downloadImage(result.change_map, "building_change_map.png")
                }
              >
                Download Change Map
              </button>
            </div>

            <div className="building-result-card">
              <h3>Detection Overlay</h3>
              <img
                src={toImageSource(result.overlay)}
                alt="Building change overlay"
              />
              <button
                className="building-download-button"
                onClick={() =>
                  downloadImage(result.overlay, "building_change_overlay.png")
                }
              >
                Download Overlay
              </button>
            </div>
          </div>

          <div className="building-disclaimer">
            <strong>Interpretation Note</strong>
            <p>
              Green indicates candidate new building pixels. Red indicates
              candidate demolished building pixels. These are predictions
              from independently generated segmentation masks, not verified
              construction or demolition events. Misalignment and model
              errors can produce false changes. Connected regions are not
              guaranteed individual buildings.
            </p>
          </div>
        </section>
      )}
    </div>
  );
}

export default BuildingChangeDetection;
