import { useState, useEffect, useCallback } from 'react';

const mockTitles = [
    "Ration Store Mismanagement",
    "Unauthorized Power Tap",
    "Waste Material Dumped",
    "Medicines Expired in Storage",
    "Private Water Supplier Price Gouging"
];
const mockEmotions = ["Calm", "Frustrated", "Distressed", "Angry", "Neutral"];
const mockAssessed = ["High Genuineness", "Under Review", "Verified via Sensor", "Low Confidence", "Action Required"];
const mockSources = ["IVR Callback", "Direct Call", "WhatsApp Bot"];

// Create 5 rows with varying number of houses to create a theater curve effect
const rowCounts = [12, 14, 16, 18, 20];
const allHouses = rowCounts.map((count, rIndex) => {
    const houses = [];
    for (let i = 0; i < count; i++) {
        houses.push(`H-${rIndex + 1}-${i < 9 ? '0' : ''}${i + 1}`);
    }
    return houses;
});

export function useDashboardData() {
    const [complaints, setComplaints] = useState(() => [
        { id: "C-9021", source: "IVR Callback", title: "Suspicious Medical Resource Pricing", emotion: "Distressed", aiAssessed: "High Genuineness", time: new Date().toLocaleTimeString() },
        { id: "C-9020", source: "Direct Call", title: "Water Pump Pressure Drop", emotion: "Frustrated", aiAssessed: "Verified via Sensor", time: new Date().toLocaleTimeString() },
    ]);

    const [metrics, setMetrics] = useState({
        waterTheft: { status: 'alert', location: 'H-1-04', drop: '40%' },
        power: { status: 'alert', location: 'H-3-12', details: 'Unauthorized tap sequence' },
        storage: { status: 'ok', details: 'Nominal' }
    });

    const [criticalHouses, setCriticalHouses] = useState(['H-1-04', 'H-3-12', 'H-5-02']);

    // ==========================================
    // REAL-TIME API INGESTION METHODS (For later)
    // ==========================================

    // Call this function when your real backend sends a new call/complaint
    const handleIncomingCallData = useCallback((callData) => {
        const newComplaint = {
            id: callData.id || `C-${Math.floor(Math.random() * 9000) + 1000}`,
            source: callData.source || "Direct Call",
            title: callData.title || "Incoming Call",
            emotion: callData.emotion || "Analyzing Tone...",
            aiAssessed: callData.aiAssessed || "Pending AI Review",
            time: new Date().toLocaleTimeString()
        };

        setComplaints(prev => [newComplaint, ...prev].slice(0, 50)); // store up to 50
    }, []);

    // Call this function when your LoRa sensors ping the dashboard
    const handleSensorMetricsUpdate = useCallback((sensorData) => {
        setMetrics(prev => {
            let next = { ...prev };
            if (sensorData.type === 'WATER_THEFT') {
                next.waterTheft = { status: 'alert', location: sensorData.location, drop: `${sensorData.drop}%` };
            } else if (sensorData.type === 'POWER_TAP') {
                next.power = { status: 'alert', location: sensorData.location, details: `Load Surge: +${sensorData.surge}kW` };
            } else if (sensorData.type === 'STORAGE') {
                next.storage = { status: sensorData.status, details: sensorData.details };
            }
            return next;
        });

        if (sensorData.location) {
            setCriticalHouses(prev => [...new Set([sensorData.location, ...prev])].slice(0, 10));
        }
    }, []);

    // ==========================================
    // TEMPORARY SIMULATOR (Remove when API is ready)
    // ==========================================
    useEffect(() => {
        const flatHouses = allHouses.flat();
        const interval = setInterval(() => {
            // Simulate real call coming in
            handleIncomingCallData({
                source: mockSources[Math.floor(Math.random() * mockSources.length)],
                title: mockTitles[Math.floor(Math.random() * mockTitles.length)],
                emotion: mockEmotions[Math.floor(Math.random() * mockEmotions.length)],
                aiAssessed: mockAssessed[Math.floor(Math.random() * mockAssessed.length)],
            });

            // Simulate real sensor update (Randomize across Water, Power, and Storage)
            const randomHouse = flatHouses[Math.floor(Math.random() * flatHouses.length)];
            const anomalyTypes = ['WATER_THEFT', 'POWER_TAP', 'STORAGE'];
            const currentAnomaly = anomalyTypes[Math.floor(Math.random() * anomalyTypes.length)];

            if (currentAnomaly === 'WATER_THEFT') {
                handleSensorMetricsUpdate({
                    type: 'WATER_THEFT', location: randomHouse, drop: Math.floor(Math.random() * 60) + 10
                });
            } else if (currentAnomaly === 'POWER_TAP') {
                handleSensorMetricsUpdate({
                    type: 'POWER_TAP', location: randomHouse, surge: Math.floor(Math.random() * 10) + 2
                });
            } else {
                handleSensorMetricsUpdate({
                    type: 'STORAGE',
                    status: Math.random() > 0.5 ? 'alert' : 'ok',
                    details: Math.random() > 0.5 ? 'Moisture High' : 'Temp Critical'
                });
            }

        }, 6000);

        return () => clearInterval(interval);
    }, [handleIncomingCallData, handleSensorMetricsUpdate]);

    return {
        complaints,
        metrics,
        allHouses,
        criticalHouses,
        handleIncomingCallData,
        handleSensorMetricsUpdate
    };
}
