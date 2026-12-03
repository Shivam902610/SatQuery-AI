import { History as HistoryIcon, ScanSearch } from "lucide-react";

export default function History({ onStartAnalysis }) {
  const records = JSON.parse(
    localStorage.getItem("satquery_history") || "[]"
  );

  return (
    <div className="overview-page">
      <div className="page-heading">
        <div>
          <p className="eyebrow">WORKSPACE / HISTORY</p>
          <h1>Analysis History</h1>
          <p>Review your previously completed satellite analyses.</p>
        </div>
      </div>

      <div className="overview-card history-card">
        {records.length === 0 ? (
          <div className="empty-activity">
            <HistoryIcon size={34} />
            <h3>No analyses yet</h3>
            <p>Your completed analyses will appear here.</p>
            <button className="primary-button" onClick={onStartAnalysis}>
              <ScanSearch size={18} />
              Start your first analysis
            </button>
          </div>
        ) : (
          records.map((record) => (
            <div className="history-item" key={record.id}>
              <div>
                <strong>{record.query}</strong>
                <p>{new Date(record.date).toLocaleString()}</p>
              </div>
              <span>{record.change_percentage}% change</span>
            </div>
          ))
        )}
      </div>
    </div>
  );
}