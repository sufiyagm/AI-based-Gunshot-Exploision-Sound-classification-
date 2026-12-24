import React, { useEffect, useRef, useState } from 'react';
import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  DEFAULT_MIN_ALERT_PEAK_DBFS,
  SAMPLE_RATE,
  analyzeRecordingWindows,
  audioBufferToMono,
  encodeWavDataUrl,
  findWindowAlert,
  resampleLinear,
} from '../audio/dsp';
import type { WindowAnalysisRow } from '../types';

interface RecordHistoryItem {
  id: string;
  time: string;
  strongestWindow: string;
  confidence: string;
  alert: string;
}

interface RecordTabProps {
  onCreateDetection: (payload: {
    category: 'gunshot' | 'explosion';
    confidence: number;
    source: 'recording';
    audioDataUrl?: string;
  }) => Promise<void>;
}

export const RecordTab: React.FC<RecordTabProps> = ({ onCreateDetection }) => {
  const [threshold, setThreshold] = useState(DEFAULT_CONFIDENCE_THRESHOLD);
  const [minPeakDbFs, setMinPeakDbFs] = useState(DEFAULT_MIN_ALERT_PEAK_DBFS);
  const [recording, setRecording] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rows, setRows] = useState<WindowAnalysisRow[] | null>(null);
  const [alertRow, setAlertRow] = useState<WindowAnalysisRow | null>(null);
  const [duration, setDuration] = useState<number>(0);
  const [analyzedAt, setAnalyzedAt] = useState<string>('');
  const [history, setHistory] = useState<RecordHistoryItem[]>([]);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        for (const t of streamRef.current.getTracks()) t.stop();
      }
    };
  }, []);

  const analyzeBlob = async (blob: Blob) => {
    setAnalyzing(true);
    setError(null);
    try {
      const arrayBuf = await blob.arrayBuffer();
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
      await ctx.close();

      const mono = audioBufferToMono(decoded);
      if (mono.length === 0) {
        throw new Error('The recording is empty.');
      }

      const result = analyzeRecordingWindows(mono, decoded.sampleRate, {
        minAlertPeakDbFs: minPeakDbFs,
      });
      const foundAlert = findWindowAlert(result.rows, threshold);
      const now = new Date().toLocaleString();

      setRows(result.rows);
      setDuration(result.durationSeconds);
      setAlertRow(foundAlert);
      setAnalyzedAt(now);

      const scored = result.rows.filter((r) => r.label !== 'silence');
      const best =
        scored.length > 0
          ? scored.reduce((a, b) => (b.confidence > a.confidence ? b : a))
          : null;

      setHistory((prev) => [
        {
          id: `${Date.now()}`,
          time: now,
          strongestWindow: best ? best.label : 'silence',
          confidence: best ? `${(best.confidence * 100).toFixed(1)}%` : '-',
          alert: foundAlert ? foundAlert.label : 'no',
        },
        ...prev,
      ]);

      if (foundAlert && (foundAlert.label === 'gunshot' || foundAlert.label === 'explosion')) {
        const resampled = resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
        const clipStart = Math.floor(foundAlert.startSeconds * SAMPLE_RATE);
        const clipEnd = Math.min(resampled.length, clipStart + SAMPLE_RATE * 3);
        const wavUrl = encodeWavDataUrl(resampled.subarray(clipStart, clipEnd), SAMPLE_RATE);
        await onCreateDetection({
          category: foundAlert.label,
          confidence: foundAlert.confidence,
          source: 'recording',
          audioDataUrl: wavUrl,
        });
      }
    } catch (err: unknown) {
      setError(
        err instanceof Error ? `Could not analyse this recording: ${err.message}` : 'Analysis failed.',
      );
    } finally {
      setAnalyzing(false);
    }
  };

  const startRecording = async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone recording is not supported in this browser.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      streamRef.current = stream;
      chunksRef.current = [];
      const recorder = new MediaRecorder(stream);
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        for (const t of stream.getTracks()) t.stop();
        streamRef.current = null;
        analyzeBlob(blob);
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? `Could not access microphone: ${err.message}`
          : 'Could not access microphone.',
      );
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    setRecording(false);
  };

  const scored = rows ? rows.filter((r) => r.label !== 'silence') : [];
  const best =
    scored.length > 0 ? scored.reduce((a, b) => (b.confidence > a.confidence ? b : a)) : null;

  return (
    <div>
      <p className="caption">
        Record a sound with your microphone. The clip is cut into overlapping 3-second windows
        (1-second hop) and analysed straight away.
      </p>

      <div className="panel" style={{ marginTop: '1rem' }}>
        <div className="controls-grid">
          <div className="control-group">
            <label htmlFor="rec-threshold">
              Alert confidence threshold: {threshold.toFixed(2)}
            </label>
            <input
              id="rec-threshold"
              type="range"
              min={0.5}
              max={0.95}
              step={0.05}
              value={threshold}
              disabled={recording}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label htmlFor="rec-loudness">
              Minimum loudness gate: {minPeakDbFs.toFixed(0)} dBFS
            </label>
            <input
              id="rec-loudness"
              type="range"
              min={-18}
              max={-1}
              step={1}
              value={minPeakDbFs}
              disabled={recording}
              onChange={(e) => setMinPeakDbFs(Number(e.target.value))}
            />
          </div>
        </div>
        <p className="caption" style={{ marginTop: '0.35rem' }}>
          Only gunshot and explosion can raise an alert (two confident windows in a row). Claps,
          snaps, knocks, and quiet impulses below the loudness gate are filtered to ambient.
        </p>

        <div className="button-row">
          {!recording ? (
            <button
              type="button"
              className="btn btn-primary"
              disabled={analyzing}
              onClick={startRecording}
            >
              Start Recording
            </button>
          ) : (
            <button type="button" className="btn btn-danger" onClick={stopRecording}>
              Stop &amp; Analyze
            </button>
          )}
          {recording && <span className="caption">Recording from microphone...</span>}
          {analyzing && <span className="caption">Analysing windows...</span>}
        </div>
      </div>

      {error && <div className="notice notice-error">{error}</div>}

      {rows && (
        <>
          <h2 className="section-title">Current classification</h2>
          {!best ? (
            <div className="notice notice-info">
              Only near-silence was heard ({duration.toFixed(1)} s). Try again closer to the sound source.
            </div>
          ) : (
            <>
              <div className="metrics-grid">
                <div className="metric-card">
                  <div className="metric-label">Predicted category</div>
                  <div className="metric-value">{best.label}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Confidence</div>
                  <div className="metric-value">{(best.confidence * 100).toFixed(1)}%</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Duration</div>
                  <div className="metric-value">{duration.toFixed(1)} s</div>
                </div>
              </div>
              <div className="progress-track">
                <div
                  className={`progress-fill ${best.label === 'gunshot' || best.label === 'explosion' ? 'threat' : ''}`}
                  style={{ width: `${Math.min(100, best.confidence * 100)}%` }}
                />
              </div>
            </>
          )}

          <h2 className="section-title">Emergency alert</h2>
          {alertRow ? (
            <div className="notice notice-error">
              POSSIBLE {alertRow.label.toUpperCase()} detected (confidence{' '}
              {(alertRow.confidence * 100).toFixed(0)}%) at {alertRow.startSeconds.toFixed(0)} s into
              the recording, analysed {analyzedAt}. A human must confirm.
            </div>
          ) : (
            <div className="notice notice-success">
              No high-confidence gunshot or explosion detected.
            </div>
          )}

          <h2 className="section-title">Window by window</h2>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Window</th>
                  <th>Class</th>
                  <th>Confidence</th>
                  <th>RMS</th>
                  <th>Peak</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.windowLabel}>
                    <td>{r.windowLabel}</td>
                    <td>{r.label}</td>
                    <td>{(r.confidence * 100).toFixed(1)}%</td>
                    <td>{r.rms.toFixed(4)}</td>
                    <td>{r.peak.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      <h2 className="section-title">Detection history (this session)</h2>
      {history.length === 0 ? (
        <p className="caption">No recordings analysed yet.</p>
      ) : (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Strongest window</th>
                <th>Confidence</th>
                <th>Alert</th>
              </tr>
            </thead>
            <tbody>
              {history.map((h) => (
                <tr key={h.id}>
                  <td>{h.time}</td>
                  <td>{h.strongestWindow}</td>
                  <td>{h.confidence}</td>
                  <td>{h.alert}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
