import React from 'react';
import './index.css';
import TheatreMap from './components/TheatreMap';
import MetricsPanel from './components/MetricsPanel';
import ComplaintsFeed from './components/ComplaintsFeed';
import { useDashboardData } from './hooks/useDashboardData';
import { Shield, Activity } from 'lucide-react';

function App() {
  const { complaints, metrics, allHouses, criticalHouses } = useDashboardData();

  return (
    <div className="dashboard-container">
      <header className="dashboard-header glass-panel animate-fade-in">
        <div className="header-title-section flex items-center" style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
          <Shield size={36} color="var(--accent-cyan)" />
          <div>
            <h1 className="title-gradient">Svan Resource Governance</h1>
            <p>Community Accountability Dashboard | Live Monitoring</p>
          </div>
        </div>
        <div className="header-stats">
          <div className="stat-badge">
            <span className="label">Network Status</span>
            <span className="value health" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Activity size={20} /> Stable
            </span>
          </div>
          <div className="stat-badge">
            <span className="label">Active Infractions</span>
            <span className="value critical">{criticalHouses.length} Alerts</span>
          </div>
        </div>
      </header>

      <main className="dashboard-main">
        <div className="left-column animate-fade-in" style={{ animationDelay: '0.1s' }}>
          <MetricsPanel metrics={metrics} />
          <ComplaintsFeed complaints={complaints} />
        </div>
        <div className="right-column animate-fade-in" style={{ animationDelay: '0.2s' }}>
          <TheatreMap allHouses={allHouses} criticalHouses={criticalHouses} />
        </div>
      </main>
    </div>
  );
}

export default App;
