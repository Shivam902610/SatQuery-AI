
import { useState } from "react";
import { Menu, X } from "lucide-react";
import Sidebar from "./components/Sidebar";
import Overview from "./pages/Overview";
import ChangeDetection from "./pages/ChangeDetection";
import BuildingDetection from "./pages/BuildingDetection";
import BuildingChangeDetection from "./pages/BuildingChangeDetection";
import History from "./pages/History";
import ModelPerformance from "./pages/ModelPerformance";
import Settings from "./pages/Settings";
import "./App.css";

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const navigate = (page) => {
    setActivePage(page);
    setSidebarOpen(false);
  };

  const renderPage = () => {
    switch (activePage) {
      case "Overview":
        return <Overview onStartAnalysis={() => navigate("Change Detection")} />;

      case "Change Detection":
        return <ChangeDetection />;

      case "Building Detection":
        return <BuildingDetection />;

      case "Building Change Detection":
        return <BuildingChangeDetection />;

      case "Analysis History":
        return <History onStartAnalysis={() => navigate("Change Detection")} />;

      case "Model Performance":
        return <ModelPerformance />;

      case "Settings":
        return <Settings />;

      case "Satellite Explorer":
        return (
          <div className="overview-page">
            <div className="page-heading">
              <p className="eyebrow">WORKSPACE / EXPLORER</p>
              <h1>Satellite Explorer</h1>
              <p>Map integration is not configured yet.</p>
            </div>
          </div>
        );

      default:
        return <Overview onStartAnalysis={() => navigate("Change Detection")} />;
    }
  };

  return (
    <div className="dashboard">
      <button
        className="mobile-menu"
        onClick={() => setSidebarOpen(!sidebarOpen)}
        aria-label="Toggle sidebar"
      >
        {sidebarOpen ? <X /> : <Menu />}
      </button>

      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <div className={`dashboard-sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <Sidebar activePage={activePage} setActivePage={navigate} />
      </div>

      <main className="dashboard-main">
        {renderPage()}

        <footer className="dashboard-footer">
          SATQUERY AI <span>·</span> Earth observation through AI
        </footer>
      </main>
    </div>
  );
}

export default App;
