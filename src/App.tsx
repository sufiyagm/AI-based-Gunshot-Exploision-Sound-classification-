import React, { useCallback, useEffect, useState } from 'react';
import { LiveMonitorTab } from './components/LiveMonitorTab';
import { RecordTab } from './components/RecordTab';
import { UploadTab } from './components/UploadTab';
import { ReportTab } from './components/ReportTab';
import type { AlertStatus, DetectionRecord } from './types';

type ActiveTab = 'live' | 'record' | 'upload' | 'report';

export const App: React.FC = () => {
  const [tab, setTab] = useState<ActiveTab>('live');
  const [detections, setDetections] = useState<DetectionRecord[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);

  const loadDetections = useCallback(async () => {
    try {
      const res = await fetch('/api/detections');
      if (!res.ok) throw new Error('Failed to load detection history.');
      const data = (await res.json()) as { detections: DetectionRecord[] };
      setDetections(data.detections);
    } catch (err: unknown) {
      setApiError(err instanceof Error ? err.message : 'Unable to reach detection API.');
    }
  }, []);

  useEffect(() => {
    loadDetections();
  }, [loadDetections]);

  const handleCreateDetection = useCallback(
    async (payload: {
      category: 'gunshot' | 'explosion';
      confidence: number;
      source: 'live' | 'recording' | 'upload';
      audioDataUrl?: string;
    }) => {
      const res = await fetch('/api/detections', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error || 'Failed to save alert.');
      }
      const data = (await res.json()) as { detection: DetectionRecord };
      setDetections((prev) => [data.detection, ...prev]);
    },
    [],
  );

  const handleUpdateStatus = useCallback(async (id: string, status: AlertStatus) => {
    const res = await fetch(`/api/detections/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    });
    if (!res.ok) {
      throw new Error('Could not update alert status.');
    }
    const data = (await res.json()) as { detection: DetectionRecord };
    setDetections((prev) => prev.map((row) => (row.id === id ? data.detection : row)));
  }, []);

  const handleAcknowledgeAll = useCallback(async () => {
    const res = await fetch('/api/detections/acknowledge-all', { method: 'POST' });
    if (!res.ok) {
      throw new Error('Could not acknowledge alerts.');
    }
    const data = (await res.json()) as { detections: DetectionRecord[] };
    setDetections(data.detections);
  }, []);

  return (
    <main className="app-shell">
      <header className="app-header">
        <h1>Real-Time AI-Based Acoustic Threat Detection</h1>
        <p className="caption">
          Classifies short audio windows into <strong>gunshot</strong>,{' '}
          <strong>explosion</strong>, <strong>vehicle</strong>, and <strong>ambient</strong>.
        </p>
      </header>

      <div className="notice notice-warning">
        <strong>Safety disclaimer:</strong> Academic prototype only — not a certified safety
        system. Predictions may be wrong, and a human must confirm every alert. Do not rely on
        this app for emergency response or personal safety.
      </div>

      <div className="notice notice-info">
        Migrated from Python/Streamlit to Node.js and React. Because this runtime does not
        include Python scikit-learn/librosa, audio classification runs directly in your browser
        using real-time Web Audio DSP feature extraction (22,050 Hz mono, 3 s windows, Mel
        filterbank, MFCCs, spectral features, crest factor, decay time, and low-frequency energy)
        with the same silence gate and alert confirmation rules. Preserved ESC-50 Random Forest
        evaluation metrics are available in the Model Report tab.
      </div>

      {apiError && <div className="notice notice-error">{apiError}</div>}

      <nav className="tabs" aria-label="Application views">
        <button
          type="button"
          className={`tab-button ${tab === 'live' ? 'active' : ''}`}
          onClick={() => setTab('live')}
        >
          Live Monitor
        </button>
        <button
          type="button"
          className={`tab-button ${tab === 'record' ? 'active' : ''}`}
          onClick={() => setTab('record')}
        >
          Record &amp; Analyze
        </button>
        <button
          type="button"
          className={`tab-button ${tab === 'upload' ? 'active' : ''}`}
          onClick={() => setTab('upload')}
        >
          Upload Audio
        </button>
        <button
          type="button"
          className={`tab-button ${tab === 'report' ? 'active' : ''}`}
          onClick={() => setTab('report')}
        >
          Model Report (ESC-50)
        </button>
      </nav>

      {tab === 'live' && (
        <LiveMonitorTab
          detections={detections}
          onCreateDetection={handleCreateDetection}
          onUpdateStatus={handleUpdateStatus}
          onAcknowledgeAll={handleAcknowledgeAll}
        />
      )}
      {tab === 'record' && <RecordTab onCreateDetection={handleCreateDetection} />}
      {tab === 'upload' && <UploadTab />}
      {tab === 'report' && <ReportTab />}

      <details className="details-box">
        <summary>How this works</summary>
        <p>
          Audio is converted to mono and resampled to 22,050 Hz, split into 3-second windows (with
          a 1-second hop during continuous monitoring or recording), checked against the silence
          gate (RMS &lt; 0.012 and peak &lt; 0.12) and raw loudness gate (default −8 dBFS),
          normalized to target RMS 0.1, and analyzed for multi-band energy (&lt; 200 Hz, 200 Hz–1
          kHz, 1–4 kHz, &gt; 4 kHz), MFCC, transient crest-factor, attack/decay, and clap-likeness
          features. Brief mid-high transients like hand claps, finger snaps, and knocks are
          filtered to ambient. An alert requires gunshot or explosion to meet the confidence
          threshold on consecutive distinct events, subject to a 15-second cooldown and event
          latch. Detection records are stored in-memory on the Node.js server (replacing the local
          CSV log).
        </p>
      </details>
    </main>
  );
};

export default App;
