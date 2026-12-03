
import {
  LayoutDashboard,
  ScanSearch,
  Building2,
  GitCompareArrows,
  Satellite,
  History,
  Activity,
  Settings,
  Orbit,
} from "lucide-react";

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Change Detection", icon: ScanSearch },
  { name: "Building Detection", icon: Building2 },
  { name: "Building Change Detection", icon: GitCompareArrows },
  { name: "Satellite Explorer", icon: Satellite },
  { name: "Analysis History", icon: History },
  { name: "Model Performance", icon: Activity },
];

export default function Sidebar({ activePage, setActivePage }) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <Orbit size={25} />
        <span>SATQUERY <b>AI</b></span>
      </div>

      <p className="sidebar-label">WORKSPACE</p>

      <nav className="sidebar-nav">
        {navigation.map(({ name, icon: Icon }) => (
          <button
            key={name}
            className={`sidebar-link ${
              activePage === name ? "active" : ""
            }`}
            onClick={() => setActivePage(name)}
          >
            <Icon size={19} />
            <span>{name}</span>
          </button>
        ))}
      </nav>

      <div className="sidebar-bottom">
        <button
          className={`sidebar-link ${
            activePage === "Settings" ? "active" : ""
          }`}
          onClick={() => setActivePage("Settings")}
        >
          <Settings size={19} />
          <span>Settings</span>
        </button>

        <div className="sidebar-status">
          <span className="status-dot" />
          AI Engine Ready
        </div>
      </div>
    </aside>
  );
}
