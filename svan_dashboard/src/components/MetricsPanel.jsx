import React from 'react';
import { Droplets, Zap, Box } from 'lucide-react';

const MetricsPanel = ({ metrics }) => {
    return (
        <div className="glass-panel card-hover" style={{ transition: 'all 0.3s ease' }}>
            <h2 style={{ fontSize: '1.25rem', marginBottom: '1rem' }}>Resource Anomalies</h2>
            <div className="metrics-list">
                <div className="metric-item alert" style={{ animation: 'fadeIn 0.5s ease-out' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        <div className="icon-wrapper" style={{ color: 'var(--accent-blue)' }}><Droplets /></div>
                        <div>
                            <div style={{ fontWeight: 500, color: 'var(--text-main)' }}>Water Theft Detection</div>
                            <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Pressure drop &gt; {metrics.waterTheft.drop} at Core Pump</div>
                        </div>
                    </div>
                    <div className="value critical" style={{ fontSize: '1.2rem' }}>{metrics.waterTheft.location}</div>
                </div>

                <div className="metric-item alert">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        <div className="icon-wrapper" style={{ color: '#f59e0b' }}><Zap /></div>
                        <div>
                            <div style={{ fontWeight: 500, color: 'var(--text-main)' }}>Power Overload</div>
                            <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{metrics.power.details}</div>
                        </div>
                    </div>
                    <div className="value critical" style={{ fontSize: '1.2rem' }}>{metrics.power.location}</div>
                </div>

                <div className="metric-item">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        <div className="icon-wrapper" style={{ color: 'var(--success-green)' }}><Box /></div>
                        <div>
                            <div style={{ fontWeight: 500, color: 'var(--text-main)' }}>Storage Monitoring</div>
                            <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Warehouse moisture levels</div>
                        </div>
                    </div>
                    <div className="value health" style={{ fontSize: '1.2rem' }}>{metrics.storage.details}</div>
                </div>
            </div>
        </div>
    );
};

export default MetricsPanel;
