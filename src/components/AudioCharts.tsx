import React, { useEffect, useRef } from 'react';
import type { MelSpectrogramData } from '../types';

/** Magma-like perceptual colormap matching librosa.display.specshow default. */
function magmaColor(norm: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, norm));
  const stops: Array<[number, number, number, number]> = [
    [0.0, 0, 0, 4],
    [0.25, 59, 15, 112],
    [0.5, 140, 41, 129],
    [0.75, 222, 73, 104],
    [0.9, 254, 159, 109],
    [1.0, 252, 253, 191],
  ];
  for (let i = 0; i < stops.length - 1; i += 1) {
    const a = stops[i];
    const b = stops[i + 1];
    if (t >= a[0] && t <= b[0]) {
      const f = (t - a[0]) / (b[0] - a[0]);
      return [
        Math.round(a[1] + (b[1] - a[1]) * f),
        Math.round(a[2] + (b[2] - a[2]) * f),
        Math.round(a[3] + (b[3] - a[3]) * f),
      ];
    }
  }
  return [252, 253, 191];
}

interface WaveformCanvasProps {
  audio: Float32Array;
  sampleRate: number;
  height?: number;
  title?: string;
}

export const WaveformCanvas: React.FC<WaveformCanvasProps> = ({
  audio,
  sampleRate,
  height = 160,
  title = 'Audio waveform (first 30 seconds at most)',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const h = canvas.height;
    const padLeft = 42;
    const padRight = 14;
    const padTop = 24;
    const padBottom = 26;
    const plotW = width - padLeft - padRight;
    const plotH = h - padTop - padBottom;
    const midY = padTop + plotH / 2;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, h);

    ctx.fillStyle = '#0f172a';
    ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(title, padLeft + plotW / 2, 16);

    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.strokeRect(padLeft, padTop, plotW, plotH);

    // Center line
    ctx.strokeStyle = '#e2e8f0';
    ctx.beginPath();
    ctx.moveTo(padLeft, midY);
    ctx.lineTo(padLeft + plotW, midY);
    ctx.stroke();

    const maxSamples = Math.min(audio.length, sampleRate * 30);
    if (maxSamples > 0) {
      let maxAmp = 0.01;
      for (let i = 0; i < maxSamples; i += 1) {
        const a = Math.abs(audio[i]);
        if (a > maxAmp) maxAmp = a;
      }

      ctx.strokeStyle = '#4169a1';
      ctx.fillStyle = '#4169a1';
      ctx.beginPath();
      const samplesPerPx = maxSamples / plotW;
      for (let x = 0; x < plotW; x += 1) {
        const start = Math.floor(x * samplesPerPx);
        const end = Math.min(maxSamples, Math.max(start + 1, Math.floor((x + 1) * samplesPerPx)));
        let minVal = 1;
        let maxVal = -1;
        for (let i = start; i < end; i += 1) {
          const v = audio[i];
          if (v < minVal) minVal = v;
          if (v > maxVal) maxVal = v;
        }
        const yTop = midY - (maxVal / maxAmp) * (plotH * 0.45);
        const yBot = midY - (minVal / maxAmp) * (plotH * 0.45);
        ctx.moveTo(padLeft + x + 0.5, yTop);
        ctx.lineTo(padLeft + x + 0.5, Math.max(yTop + 1, yBot));
      }
      ctx.stroke();
    }

    const duration = maxSamples / sampleRate;
    ctx.fillStyle = '#475569';
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    const ticks = 5;
    for (let i = 0; i <= ticks; i += 1) {
      const tx = padLeft + (plotW * i) / ticks;
      const tVal = (duration * i) / ticks;
      ctx.fillText(`${tVal.toFixed(1)}s`, tx, h - 8);
    }

    ctx.textAlign = 'right';
    ctx.fillText('+1', padLeft - 6, padTop + 10);
    ctx.fillText('0', padLeft - 6, midY + 4);
    ctx.fillText('-1', padLeft - 6, padTop + plotH - 2);
  }, [audio, sampleRate, title]);

  return (
    <canvas
      ref={canvasRef}
      width={860}
      height={height}
      className="canvas-block"
      aria-label={title}
    />
  );
};

interface MelSpectrogramCanvasProps {
  data: MelSpectrogramData;
  height?: number;
}

export const MelSpectrogramCanvas: React.FC<MelSpectrogramCanvasProps> = ({
  data,
  height = 220,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const h = canvas.height;
    const padLeft = 48;
    const padRight = 64;
    const padTop = 24;
    const padBottom = 26;
    const plotW = width - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, h);

    ctx.fillStyle = '#0f172a';
    ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Mel-spectrogram', padLeft + plotW / 2, 16);

    const img = ctx.createImageData(plotW, plotH);
    const { bands, frames, valuesDb } = data;
    for (let y = 0; y < plotH; y += 1) {
      const bandIdx = Math.min(bands - 1, Math.floor(((plotH - 1 - y) / plotH) * bands));
      for (let x = 0; x < plotW; x += 1) {
        const frameIdx = Math.min(frames - 1, Math.floor((x / plotW) * frames));
        const db = valuesDb[bandIdx * frames + frameIdx];
        const norm = (db + 80) / 80;
        const [r, g, b] = magmaColor(norm);
        const p = (y * plotW + x) * 4;
        img.data[p] = r;
        img.data[p + 1] = g;
        img.data[p + 2] = b;
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, padLeft, padTop);

    ctx.strokeStyle = '#cbd5e1';
    ctx.strokeRect(padLeft, padTop, plotW, plotH);

    // Colorbar
    const barX = padLeft + plotW + 14;
    const barW = 14;
    for (let y = 0; y < plotH; y += 1) {
      const norm = 1 - y / Math.max(1, plotH - 1);
      const [r, g, b] = magmaColor(norm);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(barX, padTop + y, barW, 1);
    }
    ctx.strokeRect(barX, padTop, barW, plotH);

    ctx.fillStyle = '#475569';
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('0 dB', barX + barW + 5, padTop + 9);
    ctx.fillText('-40 dB', barX + barW + 5, padTop + plotH / 2 + 4);
    ctx.fillText('-80 dB', barX + barW + 5, padTop + plotH);

    ctx.textAlign = 'center';
    for (let i = 0; i <= 5; i += 1) {
      const tx = padLeft + (plotW * i) / 5;
      const tVal = (data.durationSeconds * i) / 5;
      ctx.fillText(`${tVal.toFixed(1)}s`, tx, h - 8);
    }

    ctx.textAlign = 'right';
    ctx.fillText('Mel', padLeft - 6, padTop + 10);
    ctx.fillText('mid', padLeft - 6, padTop + plotH / 2 + 4);
    ctx.fillText('low', padLeft - 6, padTop + plotH - 2);
  }, [data]);

  return (
    <canvas
      ref={canvasRef}
      width={860}
      height={height}
      className="canvas-block"
      aria-label="Mel-spectrogram"
    />
  );
};
