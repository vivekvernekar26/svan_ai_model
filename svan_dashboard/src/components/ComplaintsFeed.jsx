import React from 'react';
import { Bot, PhoneCall, History } from 'lucide-react';

const ComplaintsFeed = ({ complaints }) => {
    return (
        <div className="glass-panel card-hover" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
                <h2 style={{ fontSize: '1.25rem', display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
                    <Bot color="var(--accent-purple)" />
                    AI Complaint Intelligence
                </h2>
                <History size={18} color="var(--text-muted)" />
            </div>

            <div className="complaints-list" style={{ flex: 1, overflowY: 'auto' }}>
                {complaints.map(comp => (
                    <div key={comp.id} className="complaint-card animate-fade-in">
                        <div className="complaint-header">
                            <span style={{ display: 'flex', gap: '0.4rem', alignItems: 'center' }}>
                                <PhoneCall size={14} />
                                {comp.id} • {comp.source}
                            </span>
                            <span style={{ color: 'var(--accent-cyan)' }}>{comp.time}</span>
                        </div>
                        <div className="complaint-title">
                            {comp.title}
                        </div>
                        <div style={{ marginTop: '0.25rem' }}>
                            <span className="ai-tag">🤖 {comp.aiAssessed}</span>
                            <span className="emotion-tag">{comp.emotion}</span>
                        </div>
                    </div>
                ))}
            </div>
        </div>
    );
};

export default ComplaintsFeed;
