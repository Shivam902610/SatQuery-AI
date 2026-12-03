import { Settings as SettingsIcon, Server, Globe, ShieldCheck } from "lucide-react";

export default function Settings() {
  return (
    <div className="overview-page">
      <div className="page-heading">
        <div>
          <p className="eyebrow">SYSTEM / CONFIGURATION</p>
          <h1>Settings</h1>
          <p>SatQuery AI application information and configuration.</p>
        </div>
      </div>

      <div className="overview-card settings-card">
        <SettingsIcon size={25} />
        <h2>Application</h2>
        <div className="setting-row">
          <span>Application name</span>
          <strong>SatQuery AI</strong>
        </div>
        <div className="setting-row">
          <span>Environment</span>
          <strong>Local development</strong>
        </div>
      </div>

      <div className="overview-card settings-card">
        <Server size={25} />
        <h2>AI Models</h2>
        <div className="setting-row">
          <span>Vision model</span>
          <strong>Siamese U-Net</strong>
        </div>
        <div className="setting-row">
          <span>Language model</span>
          <strong>XLM-RoBERTa</strong>
        </div>
      </div>

      <div className="overview-card settings-card">
        <Globe size={25} />
        <h2>Supported Languages</h2>
        <div className="setting-row">
          <span>English</span>
          <strong>Supported</strong>
        </div>
        <div className="setting-row">
          <span>Hindi</span>
          <strong>Supported</strong>
        </div>
        <div className="setting-row">
          <span>Punjabi</span>
          <strong>Supported</strong>
        </div>
      </div>

      <div className="overview-card settings-card">
        <ShieldCheck size={25} />
        <h2>Privacy</h2>
        <p>Analysis requests are sent to your configured backend.</p>
        <p>No cloud storage or account synchronization is configured.</p>
      </div>
    </div>
  );
}