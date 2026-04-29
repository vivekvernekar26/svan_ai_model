import React, { useState } from 'react';
import { Home, Droplet, Zap, AlertTriangle, X } from 'lucide-react';

const TheatreMap = ({ allHouses = [], criticalHouses = [] }) => {
    const [selectedHouse, setSelectedHouse] = useState(null);

    const handleHouseClick = (houseId, isCritical) => {
        setSelectedHouse({
            id: houseId,
            isCritical,
            waterUsage: Math.floor(Math.random() * 500) + 100, // Liters
            powerUsage: Math.floor(Math.random() * 20) + 2,    // kWh
            status: isCritical ? 'Critical Infraction Detected' : 'Nominal Data'
        });
    };

    return (
        <div className="theatre-map-wrapper glass-panel card-hover" style={{ position: 'relative', overflow: 'hidden' }}>
            <div className="map-header">
                <div>
                    <h2 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <Home color="var(--accent-cyan)" />
                        Community Infrastructure Map
                    </h2>
                    <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: '0.25rem' }}>
                        Live sensor tracking for Water & Power grids
                    </p>
                </div>
                <div className="map-legend">
                    <div className="legend-item">
                        <span className="legend-color status-normal"></span> Normal
                    </div>
                    <div className="legend-item">
                        <span className="legend-color status-critical"></span> Critical / Infraction
                    </div>
                </div>
            </div>

            <div className="grid-container">
                {/* Main Shared Water Source */}
                <div className="water-source" title="Central Pump Station">
                    <Droplet color="#fff" size={28} />
                    <div className="water-line"></div>
                </div>

                {allHouses.map((row, rIndex) => (
                    <div className="grid-row" key={`row-${rIndex}`}>
                        {row.map((houseId) => {
                            const isCritical = criticalHouses.includes(houseId);
                            return (
                                <div
                                    key={houseId}
                                    className={`house-node ${isCritical ? 'critical' : ''}`}
                                    title={`${houseId}${isCritical ? ' - ALERT RECORDED' : ''}`}
                                    onClick={() => handleHouseClick(houseId, isCritical)}
                                >
                                    {isCritical ? <AlertTriangle size={14} color="#fff" /> : null}
                                </div>
                            );
                        })}
                    </div>
                ))}
            </div>

            {/* Interactive Modal Overlay */}
            {selectedHouse && (
                <div className="modal-overlay" onClick={() => setSelectedHouse(null)}>
                    <div className="modal-content glass-panel" onClick={e => e.stopPropagation()}>
                        <button className="modal-close" onClick={() => setSelectedHouse(null)}>
                            <X size={20} />
                        </button>
                        <h3 style={{ fontSize: '1.5rem', marginBottom: '1rem', color: 'var(--text-main)', display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
                            <Home size={24} color="var(--text-muted)" />
                            Household {selectedHouse.id}
                        </h3>

                        <div className={`status-banner ${selectedHouse.isCritical ? 'critical' : 'nominal'}`}>
                            {selectedHouse.status}
                        </div>

                        <div className="usage-stats">
                            <div className="stat-card">
                                <Droplet color="var(--accent-blue)" />
                                <div className="stat-info">
                                    <span className="label">Live Water Usage</span>
                                    <span className="val">{selectedHouse.waterUsage} L</span>
                                </div>
                            </div>
                            <div className="stat-card">
                                <Zap color="#f59e0b" />
                                <div className="stat-info">
                                    <span className="label">Power Load</span>
                                    <span className="val">{selectedHouse.powerUsage} kWh</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
};

export default TheatreMap;
