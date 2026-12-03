import {
  ArrowUpRight,
  ScanSearch,
  Satellite,
  Activity,
  Image,
  BrainCircuit,
  ArrowRight,
} from "lucide-react";

export default function Overview({ onStartAnalysis }) {
  return (
    <div className="overview-page">
      <div className="page-heading">
        <div>
          <p className="eyebrow">DASHBOARD / OVERVIEW</p>
          <h1>Welcome to SatQuery AI</h1>
          <p>Explore satellite imagery and understand geographical changes.</p>
        </div>

        <button className="primary-button" onClick={onStartAnalysis}>
          <ScanSearch size={18} />
          New Analysis
        </button>
      </div>

      <div className="overview-stats">
        <div className="stat-card">
          <Image />
          <span>Images Analyzed</span>
          <strong>—</strong>
          <small>No analysis history yet</small>
        </div>

        <div className="stat-card">
          <ScanSearch />
          <span>Change Detection</span>
          <strong>Ready</strong>
          <small>Siamese U-Net model</small>
        </div>

        <div className="stat-card">
          <BrainCircuit />
          <span>Language Understanding</span>
          <strong>Ready</strong>
          <small>Multilingual XLM-R</small>
        </div>

        <div className="stat-card">
          <Activity />
          <span>System Status</span>
          <strong className="ready-text">Online</strong>
          <small>Local AI architecture</small>
        </div>
      </div>

      <div className="overview-grid">
        <div className="overview-card featured-card">
          <div className="card-top">
            <div>
              <span className="card-label">GET STARTED</span>
              <h2>Analyze satellite imagery</h2>
              <p>
                Upload two satellite images and ask questions
                about geographical changes using natural language.
              </p>
            </div>
            <Satellite size={35} />
          </div>

          <button className="text-button" onClick={onStartAnalysis}>
            Start analyzing <ArrowRight size={17} />
          </button>
        </div>

        <div className="overview-card">
          <span className="card-label">AI CAPABILITIES</span>
          <h2>Built for Earth observation</h2>

          <div className="capability-item">
            <ScanSearch size={19} />
            <div>
              <strong>Change Detection</strong>
              <p>Identify geographical changes between images.</p>
            </div>
          </div>

          <div className="capability-item">
            <BrainCircuit size={19} />
            <div>
              <strong>Multilingual Queries</strong>
              <p>Understand English, Hindi and Punjabi queries.</p>
            </div>
          </div>
        </div>
      </div>

      <div className="overview-card activity-card">
        <div className="activity-heading">
          <div>
            <span className="card-label">WORKSPACE</span>
            <h2>Recent activity</h2>
          </div>
          <ArrowUpRight size={20} />
        </div>

        <div className="empty-activity">
          <Image size={30} />
          <strong>No analyses yet</strong>
          <p>Your completed analyses will appear here.</p>
          <button className="text-button" onClick={onStartAnalysis}>
            Run your first analysis <ArrowRight size={16} />
          </button>
        </div>
      </div>
    </div>
  );
}