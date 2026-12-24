import React, { useState } from 'react';
import {
  audioBufferToMono,
  classifyAudioClip,
  computeMelSpectrogram,
} from '../audio/dsp';
import type { ClassificationResult, MelSpectrogramData, SoundClass } from '../types';
import { MelSpectrogramCanvas, WaveformCanvas } from './AudioCharts';

export const UploadTab: React.FC = () => {
  const [fileName, setFileName] = useState<string | null>(null);
  const [audioData, setAudioData] = useState<Float32Array | null>(null);
  const [sampleRate, setSampleRate] = useState<number>(22050);
  const [melData, setMelData] = useState<MelSpectrogramData | null>(null);
  const [prediction, setPrediction] = useState<ClassificationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setLoading(true);
    setError(null);
    setFileName(file.name);

    try {
      const arrayBuf = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
      await ctx.close();

      const mono = audioBufferToMono(decoded);
      if (mono.length === 0) {
        throw new Error('The uploaded audio file is empty.');
      }

      const maxDisplaySamples = Math.min(mono.length, decoded.sampleRate * 30);
      const displaySlice = mono.subarray(0, maxDisplaySamples);
      const mel = computeMelSpectrogram(displaySlice, decoded.sampleRate);
      const result = classifyAudioClip(mono, decoded.sampleRate);

      setAudioData(mono);
      setSampleRate(decoded.sampleRate);
      setMelData(mel);
      setPrediction(result);
    } catch (err: unknown) {
      setAudioData(null);
      setMelData(null);
      setPrediction(null);
      setError(
        err instanceof Error
          ? `Could not process this audio file: ${err.message}`
          : 'Could not process this audio file.',
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <p className="caption">
        Upload a short audio clip to compare it with the gunshot, explosion, vehicle, and ambient
        classes.
      </p>

      <div className="file-drop" style={{ marginTop: '1rem' }}>
        <label htmlFor="audio-upload" style={{ fontWeight: 600, display: 'block' }}>
          Choose an audio file (WAV, FLAC, OGG, MP3, M4A)
        </label>
        <input
          id="audio-upload"
          type="file"
          accept=".wav,.flac,.ogg,.mp3,.m4a,audio/*"
          onChange={handleFileChange}
        />
        {fileName && (
          <div className="muted-note">
            Selected: {fileName} {loading ? '· Decoding and analysing...' : ''}
          </div>
        )}
      </div>

      {error && <div className="notice notice-error">{error}</div>}

      {audioData && melData && prediction && (
        <>
          <h2 className="section-title">Waveform</h2>
          <WaveformCanvas audio={audioData} sampleRate={sampleRate} />

          <h2 className="section-title">Mel-spectrogram</h2>
          <MelSpectrogramCanvas data={melData} />

          <h2 className="section-title">Prediction</h2>
          <p style={{ margin: '0.25rem 0 0.5rem', fontWeight: 500 }}>{prediction.message}</p>
          <div className="progress-track">
            <div
              className={`progress-fill ${prediction.label === 'gunshot' || prediction.label === 'explosion' ? 'threat' : ''}`}
              style={{ width: `${Math.min(100, Math.max(0, prediction.confidence * 100))}%` }}
            />
          </div>
          <p className="caption">
            Model confidence is not a calibrated probability or a substitute for human judgment.
          </p>

          <div className="prob-list" style={{ marginTop: '1rem' }}>
            {(['gunshot', 'explosion', 'vehicle', 'ambient'] as SoundClass[]).map((name) => (
              <div key={name} className="prob-row">
                <span>{name}</span>
                <div className="progress-track" style={{ margin: 0 }}>
                  <div
                    className={`progress-fill ${name === 'gunshot' || name === 'explosion' ? 'threat' : ''}`}
                    style={{ width: `${(prediction.probabilities[name] * 100).toFixed(1)}%` }}
                  />
                </div>
                <span style={{ textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>
                  {(prediction.probabilities[name] * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>

          {prediction.features && (
            <details className="details-box" open>
              <summary>Extracted acoustic features (22,050 Hz mono, 3 s window)</summary>
              <div className="metrics-grid" style={{ marginTop: '0.85rem' }}>
                <div className="metric-card">
                  <div className="metric-label">RMS</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.rms.toFixed(4)}
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Peak / mean RMS</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.peakToMeanRmsRatio.toFixed(2)}
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Decay after peak</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.decayTimeSeconds.toFixed(2)} s
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Energy &lt; 200 Hz</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {(prediction.features.energyShareBelow200Hz * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Spectral centroid</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.spectralCentroidHz.toFixed(0)} Hz
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Zero-crossing rate</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.zeroCrossingRate.toFixed(4)}
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Spectral rolloff (85%)</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.spectralRolloffHz.toFixed(0)} Hz
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Raw peak</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.rawPeakDbFs.toFixed(1)} dBFS
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Energy 1–4 kHz</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {(prediction.features.energyShare1kTo4kHz * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Attack time</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.attackTimeSeconds.toFixed(3)} s
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Clap likeness</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {(prediction.features.clapLikeness * 100).toFixed(0)}%
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Spectral flatness</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>
                    {prediction.features.spectralFlatness.toFixed(4)}
                  </div>
                </div>
              </div>
            </details>
          )}
        </>
      )}
    </div>
  );
};
