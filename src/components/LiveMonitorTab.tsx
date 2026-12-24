import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ALERT_CLASSES,
  CLIP_SECONDS,
  DEFAULT_CONFIDENCE_THRESHOLD,
  DEFAULT_CONSECUTIVE_WINDOWS,
  DEFAULT_COOLDOWN_SECONDS,
  DEFAULT_MIN_ALERT_PEAK_DBFS,
  HOP_SECONDS,
  QUIET_PEAK,
  QUIET_RMS,
  classifyAudioClip,
  computeRmsAndPeak,
  encodeWavDataUrl,
  linearToDbFs,
  resampleLinear,
  SAMPLE_RATE,
} from '../audio/dsp';
import type { AlertStatus, DetectionRecord, SoundClass } from '../types';
import { WaveformCanvas } from './AudioCharts';

interface LiveMonitorTabProps {
  detections: DetectionRecord[];
  onCreateDetection: (payload: {
    category: 'gunshot' | 'explosion';
    confidence: number;
    source: 'live';
    audioDataUrl?: string;
  }) => Promise<void>;
  onUpdateStatus: (id: string, status: AlertStatus) => Promise<void>;
  onAcknowledgeAll: () => Promise<void>;
}

export const LiveMonitorTab: React.FC<LiveMonitorTabProps> = ({
  detections,
  onCreateDetection,
  onUpdateStatus,
  onAcknowledgeAll,
}) => {
  const [threshold, setThreshold] = useState(DEFAULT_CONFIDENCE_THRESHOLD);
  const [consecutiveNeeded, setConsecutiveNeeded] = useState(DEFAULT_CONSECUTIVE_WINDOWS);
  const [minPeakDbFs, setMinPeakDbFs] = useState(DEFAULT_MIN_ALERT_PEAK_DBFS);
  const [active, setActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [windowsAnalyzed, setWindowsAnalyzed] = useState(0);
  const [currentLabel, setCurrentLabel] = useState<SoundClass | 'silence' | '-'>('-');
  const [currentConfidence, setCurrentConfidence] = useState(0);
  const [currentPeakDbFs, setCurrentPeakDbFs] = useState<number | null>(null);
  const [filterNote, setFilterNote] = useState<string | null>(null);
  const [currentProbs, setCurrentProbs] = useState<Record<SoundClass, number> | null>(null);
  const [latestWaveform, setLatestWaveform] = useState<Float32Array | null>(null);
  const [latestSampleRate, setLatestSampleRate] = useState(SAMPLE_RATE);

  const audioContextRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const bufferRef = useRef<Float32Array>(new Float32Array(0));
  const freshSamplesRef = useRef(0);
  const totalSamplesRef = useRef(0);
  const lastCountedPeakSampleRef = useRef(-Infinity);
  const inputRateRef = useRef(48000);
  const streakClassRef = useRef<string | null>(null);
  const streakCountRef = useRef(0);
  const lastAlertAtRef = useRef<Record<string, number>>({});
  const eventLatchedRef = useRef(false);
  const clearStreakRef = useRef(0);

  const thresholdRef = useRef(threshold);
  const consecutiveRef = useRef(consecutiveNeeded);
  const minPeakDbFsRef = useRef(minPeakDbFs);
  useEffect(() => {
    thresholdRef.current = threshold;
  }, [threshold]);
  useEffect(() => {
    consecutiveRef.current = consecutiveNeeded;
  }, [consecutiveNeeded]);
  useEffect(() => {
    minPeakDbFsRef.current = minPeakDbFs;
  }, [minPeakDbFs]);

  const stopMonitoring = useCallback(() => {
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current.onaudioprocess = null;
      processorRef.current = null;
    }
    if (sourceRef.current) {
      sourceRef.current.disconnect();
      sourceRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (audioContextRef.current) {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
    }
    freshSamplesRef.current = 0;
    totalSamplesRef.current = 0;
    lastCountedPeakSampleRef.current = -Infinity;
    streakClassRef.current = null;
    streakCountRef.current = 0;
    eventLatchedRef.current = false;
    clearStreakRef.current = 0;
    setFilterNote(null);
    setActive(false);
  }, []);

  useEffect(() => () => stopMonitoring(), [stopMonitoring]);

  const handleAnalyzeWindow = useCallback(
    (windowSamples: Float32Array, sr: number, windowEndTotalSamples: number) => {
      setWindowsAnalyzed((prev) => prev + 1);
      setLatestWaveform(new Float32Array(windowSamples));
      setLatestSampleRate(sr);

      const { rms, peak } = computeRmsAndPeak(windowSamples);
      setCurrentPeakDbFs(linearToDbFs(peak));
      if (rms < QUIET_RMS && peak < QUIET_PEAK) {
        setCurrentLabel('silence');
        setCurrentConfidence(0);
        setCurrentProbs(null);
        setFilterNote(null);
        streakClassRef.current = null;
        streakCountRef.current = 0;
        if (eventLatchedRef.current) {
          clearStreakRef.current += 1;
          if (clearStreakRef.current >= consecutiveRef.current) {
            eventLatchedRef.current = false;
            clearStreakRef.current = 0;
          }
        }
        return;
      }

      const result = classifyAudioClip(windowSamples, sr, {
        minAlertPeakDbFs: minPeakDbFsRef.current,
      });
      setCurrentLabel(result.label);
      setCurrentConfidence(result.confidence);
      setCurrentProbs(result.probabilities);
      setFilterNote(result.filteredAsTransient ? result.filterReason ?? null : null);

      const qualifies =
        ALERT_CLASSES.has(result.label) && result.confidence >= thresholdRef.current;

      if (!qualifies) {
        streakClassRef.current = null;
        streakCountRef.current = 0;
        if (eventLatchedRef.current) {
          if (ALERT_CLASSES.has(result.label)) {
            clearStreakRef.current = 0;
          } else {
            clearStreakRef.current += 1;
            if (clearStreakRef.current >= consecutiveRef.current) {
              eventLatchedRef.current = false;
              clearStreakRef.current = 0;
            }
          }
        }
        return;
      }

      clearStreakRef.current = 0;
      if (eventLatchedRef.current) {
        return;
      }

      // Deduplicate a single transient sliding through consecutive overlapping 3-second windows.
      const peakRatio = result.features?.peakSampleRatio ?? 0.5;
      const absPeakSample =
        windowEndTotalSamples - windowSamples.length + Math.round(peakRatio * windowSamples.length);
      const hopSamples = Math.floor(HOP_SECONDS * sr);
      const newestHop = windowSamples.subarray(Math.max(0, windowSamples.length - hopSamples));
      const { rms: newestHopRms } = computeRmsAndPeak(newestHop);
      const isDistinctPeak = absPeakSample - lastCountedPeakSampleRef.current >= Math.floor(sr * 0.65);
      const isSustainedInNewHop = newestHopRms >= 0.032;

      if (!isDistinctPeak && !isSustainedInNewHop) {
        return;
      }
      lastCountedPeakSampleRef.current = absPeakSample;

      if (streakClassRef.current === result.label) {
        streakCountRef.current += 1;
      } else {
        streakClassRef.current = result.label;
        streakCountRef.current = 1;
      }

      if (streakCountRef.current < consecutiveRef.current) {
        return;
      }

      streakCountRef.current = 0;
      const nowMs = Date.now();
      const prevMs = lastAlertAtRef.current[result.label] ?? -Infinity;
      if (nowMs - prevMs < DEFAULT_COOLDOWN_SECONDS * 1000) {
        return;
      }

      lastAlertAtRef.current[result.label] = nowMs;
      eventLatchedRef.current = true;

      const resampled = resampleLinear(windowSamples, sr, SAMPLE_RATE);
      const audioDataUrl = encodeWavDataUrl(resampled, SAMPLE_RATE);

      onCreateDetection({
        category: result.label as 'gunshot' | 'explosion',
        confidence: result.confidence,
        source: 'live',
        audioDataUrl,
      }).catch((err: unknown) => {
        setError(err instanceof Error ? err.message : 'Failed to log detection alert.');
      });
    },
    [onCreateDetection],
  );

  const startMonitoring = async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone access is not available in this browser.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        video: false,
      });
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      await ctx.resume();

      inputRateRef.current = ctx.sampleRate;
      bufferRef.current = new Float32Array(0);
      freshSamplesRef.current = 0;
      totalSamplesRef.current = 0;
      lastCountedPeakSampleRef.current = -Infinity;

      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);

      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        const sr = inputRateRef.current;
        const maxLen = Math.floor(CLIP_SECONDS * sr);
        const prev = bufferRef.current;
        const combined = new Float32Array(Math.min(maxLen, prev.length + input.length));
        if (prev.length + input.length <= maxLen) {
          combined.set(prev, 0);
          combined.set(input, prev.length);
        } else {
          const drop = prev.length + input.length - maxLen;
          if (drop < prev.length) {
            combined.set(prev.subarray(drop), 0);
            combined.set(input, prev.length - drop);
          } else {
            combined.set(input.subarray(input.length - maxLen), 0);
          }
        }
        bufferRef.current = combined;
        freshSamplesRef.current += input.length;
        totalSamplesRef.current += input.length;

        const hopSamples = Math.floor(HOP_SECONDS * sr);
        if (combined.length >= maxLen && freshSamplesRef.current >= hopSamples) {
          freshSamplesRef.current = 0;
          handleAnalyzeWindow(combined, sr, totalSamplesRef.current);
        }
      };

      // Connect through a zero-gain node so audio isn't echoed to speakers
      const mute = ctx.createGain();
      mute.gain.value = 0;
      source.connect(processor);
      processor.connect(mute);
      mute.connect(ctx.destination);

      streamRef.current = stream;
      audioContextRef.current = ctx;
      sourceRef.current = source;
      processorRef.current = processor;
      setActive(true);
    } catch (err: unknown) {
      stopMonitoring();
      setError(
        err instanceof Error
          ? `Could not access microphone: ${err.message}`
          : 'Could not access microphone. Check browser permissions.',
      );
    }
  };

  const pendingAlerts = detections.filter((d) => d.status === 'Pending');
  const isThreat = currentLabel === 'gunshot' || currentLabel === 'explosion';

  return (
    <div>
      <p className="caption">
        Browser microphone, 3-second rolling windows, about one analysis per second.
        Audio is analysed in memory unless a confirmed alert saves a 3-second clip for review.
      </p>

      <div className="panel" style={{ marginTop: '1rem' }}>
        <div className="controls-grid">
          <div className="control-group">
            <label htmlFor="live-threshold">
              Alert confidence threshold: {threshold.toFixed(2)}
            </label>
            <input
              id="live-threshold"
              type="range"
              min={0.5}
              max={0.95}
              step={0.05}
              value={threshold}
              disabled={active}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label htmlFor="live-consecutive">
              Consecutive windows needed: {consecutiveNeeded}
            </label>
            <input
              id="live-consecutive"
              type="range"
              min={1}
              max={4}
              step={1}
              value={consecutiveNeeded}
              disabled={active}
              onChange={(e) => setConsecutiveNeeded(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label htmlFor="live-loudness">
              Minimum loudness gate: {minPeakDbFs.toFixed(0)} dBFS
            </label>
            <input
              id="live-loudness"
              type="range"
              min={-18}
              max={-1}
              step={1}
              value={minPeakDbFs}
              onChange={(e) => setMinPeakDbFs(Number(e.target.value))}
            />
          </div>
        </div>
        <p className="caption">
          Only gunshot and explosion can alert. Claps, snaps, knocks, and quiet impulses below the
          loudness gate are filtered to ambient. 15 s cooldown after each alert.
        </p>

        <div className="button-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={active}
            onClick={startMonitoring}
          >
            Start Monitoring
          </button>
          <button
            type="button"
            className="btn"
            disabled={!active}
            onClick={stopMonitoring}
          >
            Stop Monitoring
          </button>
          <span className="caption">Analyzed windows: {windowsAnalyzed}</span>
        </div>
      </div>

      {error && <div className="notice notice-error">{error}</div>}

      <div className={`notice ${active ? 'notice-success' : 'notice-info'}`}>
        {active
          ? `Microphone status: Active · Analyzed windows: ${windowsAnalyzed}`
          : 'Microphone status: Inactive. Press Start Monitoring to begin.'}
      </div>

      <h2 className="section-title">Current classification</h2>
      <div className="metrics-grid">
        <div className="metric-card">
          <div className="metric-label">Predicted category</div>
          <div className="metric-value">{currentLabel}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Confidence</div>
          <div className="metric-value">{(currentConfidence * 100).toFixed(1)}%</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Window peak</div>
          <div className="metric-value">
            {currentPeakDbFs === null ? '-' : `${currentPeakDbFs.toFixed(1)} dBFS`}
          </div>
        </div>
      </div>
      {filterNote && <div className="notice notice-info">{filterNote}</div>}
      <div className="progress-track">
        <div
          className={`progress-fill ${isThreat ? 'threat' : ''}`}
          style={{ width: `${Math.min(100, Math.max(0, currentConfidence * 100))}%` }}
        />
      </div>

      {currentProbs && (
        <div className="prob-list">
          {(['gunshot', 'explosion', 'vehicle', 'ambient'] as SoundClass[]).map((name) => (
            <div key={name} className="prob-row">
              <span>{name}</span>
              <div className="progress-track" style={{ margin: 0 }}>
                <div
                  className={`progress-fill ${name === 'gunshot' || name === 'explosion' ? 'threat' : ''}`}
                  style={{ width: `${(currentProbs[name] * 100).toFixed(1)}%` }}
                />
              </div>
              <span style={{ textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>
                {(currentProbs[name] * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      )}

      {latestWaveform && (
        <div style={{ marginTop: '1rem' }}>
          <WaveformCanvas
            audio={latestWaveform}
            sampleRate={latestSampleRate}
            height={130}
            title="Latest 3-second rolling window"
          />
        </div>
      )}

      <h2 className="section-title">Emergency alerts</h2>
      {pendingAlerts.length === 0 ? (
        <p className="caption">No unacknowledged high-confidence alerts.</p>
      ) : (
        <div>
          <div className="button-row">
            <button type="button" className="btn" onClick={onAcknowledgeAll}>
              Acknowledge all ({pendingAlerts.length})
            </button>
          </div>
          {pendingAlerts.map((alert) => (
            <div key={alert.id} className="alert-card">
              <div className="alert-card-header">
                POSSIBLE {alert.category.toUpperCase()} ({(alert.confidence * 100).toFixed(1)}%) ·{' '}
                {new Date(alert.timestamp).toLocaleString()} · A human must confirm.
              </div>
              <div className="caption" style={{ color: '#7f1d1d' }}>
                Clip reference: {alert.audioFile}
              </div>
              {alert.audioDataUrl && <audio controls src={alert.audioDataUrl} />}
              <div className="button-row">
                <button
                  type="button"
                  className="btn"
                  onClick={() => onUpdateStatus(alert.id, 'Acknowledged')}
                >
                  Acknowledge
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => onUpdateStatus(alert.id, 'Dismissed')}
                >
                  Dismiss
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      <h2 className="section-title">Detection history</h2>
      {detections.length === 0 ? (
        <p className="caption">Confirmed detections will appear here.</p>
      ) : (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Category</th>
                <th>Confidence</th>
                <th>Source</th>
                <th>Status</th>
                <th>Audio clip</th>
              </tr>
            </thead>
            <tbody>
              {detections.map((row) => (
                <tr key={row.id}>
                  <td>{new Date(row.timestamp).toLocaleString()}</td>
                  <td>{row.category}</td>
                  <td>{(row.confidence * 100).toFixed(1)}%</td>
                  <td>{row.source}</td>
                  <td>
                    <span className={`status-tag ${row.status.toLowerCase()}`}>
                      {row.status}
                    </span>
                  </td>
                  <td>{row.audioFile}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
