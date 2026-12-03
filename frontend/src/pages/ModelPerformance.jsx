import { BrainCircuit, ScanSearch, Languages, Activity } from "lucide-react";

export default function ModelPerformance() {
  const metrics = [
    { label: "Precision", value: "83.41%" },
    { label: "Recall", value: "82.80%" },
    { label: "F1 Score", value: "83.10%" },
    { label: "IoU", value: "71.09%" },
  ];

  return (
    <div className="overview-page">
      <div className="page-heading">
        <div>
          <p className="eyebrow">SYSTEM / MODEL PERFORMANCE</p>
          <h1>Model Performance</h1>
          <p>Evaluation results from your trained AI models.</p>
        </div>
      </div>

      <div className="overview-grid">
        <div className="overview-card">
          <ScanSearch size={25} />
          <h2>Siamese U-Net</h2>
          <p>Satellite image change detection</p>
          <span className="tag">Trained model</span>
        </div>

        <div className="overview-card">
          <Languages size={25} />
          <h2>XLM-RoBERTa</h2>
          <p>Multilingual intent classification</p>
          <span className="tag">Trained model</span>
        </div>
      </div>

      <div className="overview-card performance-card">
        <div className="card-label">CHANGE DETECTION / TEST SET</div>
        <h2>Siamese U-Net Evaluation</h2>

        <div className="overview-stats">
          {metrics.map((metric) => (
            <div className="stat-card" key={metric.label}>
              <span>{metric.label}</span>
              <strong>{metric.value}</strong>
            </div>
          ))}
        </div>

        <p className="performance-note">
          Evaluated on 512 test patches from the LEVIR-CD dataset.
        </p>
      </div>

      <div className="overview-card performance-card">
        <div className="card-label">NLP / HELD-OUT TEST SET</div>
        <h2>XLM-RoBERTa Evaluation</h2>

        <div className="overview-stats">
          <div className="stat-card">
            <span>Accuracy</span>
            <strong>96.10%</strong>
          </div>

          <div className="stat-card">
            <span>Macro F1</span>
            <strong>96.10%</strong>
          </div>
        </div>

        <p className="performance-note">
          Multilingual intent classification across English, Hindi and Punjabi.
        </p>
      </div>
    </div>
  );
}