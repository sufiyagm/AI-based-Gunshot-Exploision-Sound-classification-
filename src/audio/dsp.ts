import type {
  AudioFeatures,
  ClassificationResult,
  MelSpectrogramData,
  SoundClass,
  WindowAnalysisRow,
} from '../types';

// Constants mirrored from gunshot-classifier/src/config.py and public_live_app.py
export const SAMPLE_RATE = 22_050;
export const CLIP_SECONDS = 3.0;
export const CLIP_SAMPLES = Math.floor(SAMPLE_RATE * CLIP_SECONDS);
export const HOP_SECONDS = 1.0;
export const MAX_ANALYSIS_SECONDS = 30;
export const TARGET_RMS = 0.1;
export const SILENCE_RMS_THRESHOLD = 0.008;
export const QUIET_RMS = 0.012;
export const QUIET_PEAK = 0.12;
export const N_FFT = 2048;
export const HOP_LENGTH = 512;
export const N_MELS = 32;
export const N_MFCC = 13;
export const CLASS_NAMES: readonly SoundClass[] = [
  'gunshot',
  'explosion',
  'vehicle',
  'ambient',
];
export const ALERT_CLASSES = new Set<string>(['gunshot', 'explosion']);
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.8;
export const DEFAULT_CONSECUTIVE_WINDOWS = 2;
export const DEFAULT_COOLDOWN_SECONDS = 15.0;
export const DEFAULT_MIN_ALERT_PEAK_DBFS = -8.0;

export function linearToDbFs(amp: number): number {
  return 20 * Math.log10(Math.max(amp, 1e-8));
}

/** Convert multi-channel AudioBuffer to a mono Float32Array. */
export function audioBufferToMono(buffer: AudioBuffer): Float32Array {
  if (buffer.numberOfChannels === 1) {
    return new Float32Array(buffer.getChannelData(0));
  }
  const length = buffer.length;
  const mono = new Float32Array(length);
  const inv = 1 / buffer.numberOfChannels;
  for (let ch = 0; ch < buffer.numberOfChannels; ch += 1) {
    const channelData = buffer.getChannelData(ch);
    for (let i = 0; i < length; i += 1) {
      mono[i] += channelData[i] * inv;
    }
  }
  return mono;
}

/** Linear-interpolation resampler to match the original model's 22,050 Hz rate. */
export function resampleLinear(
  signal: Float32Array,
  origRate: number,
  targetRate: number = SAMPLE_RATE,
): Float32Array {
  if (origRate === targetRate || signal.length === 0) {
    return signal;
  }
  const ratio = origRate / targetRate;
  const outLength = Math.max(1, Math.round(signal.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = signal[Math.min(idx, signal.length - 1)];
    const b = signal[Math.min(idx + 1, signal.length - 1)];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function computeRmsAndPeak(signal: Float32Array): { rms: number; peak: number } {
  if (signal.length === 0) {
    return { rms: 0, peak: 0 };
  }
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < signal.length; i += 1) {
    const v = signal[i];
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  return { rms: Math.sqrt(sumSq / signal.length), peak };
}

export function isNearSilent(
  signal: Float32Array,
  rmsThreshold: number = SILENCE_RMS_THRESHOLD,
): boolean {
  const { rms } = computeRmsAndPeak(signal);
  return rms < rmsThreshold;
}

export function isWindowQuiet(signal: Float32Array): boolean {
  const { rms, peak } = computeRmsAndPeak(signal);
  return rms < QUIET_RMS && peak < QUIET_PEAK;
}

/** Normalize to target RMS and clip peak <= 1.0 (matches src/features.py). */
export function normalizeAudio(signal: Float32Array): Float32Array {
  const { rms } = computeRmsAndPeak(signal);
  const out = new Float32Array(signal.length);
  if (rms <= 1e-8) {
    return out;
  }
  const gain = TARGET_RMS / rms;
  let maxAbs = 0;
  for (let i = 0; i < signal.length; i += 1) {
    const val = signal[i] * gain;
    out[i] = val;
    const a = Math.abs(val);
    if (a > maxAbs) maxAbs = a;
  }
  if (maxAbs > 1.0) {
    const inv = 1.0 / maxAbs;
    for (let i = 0; i < out.length; i += 1) {
      out[i] *= inv;
    }
  }
  return out;
}

export function padOrTrim(signal: Float32Array, length: number = CLIP_SAMPLES): Float32Array {
  if (signal.length === length) {
    return signal;
  }
  const out = new Float32Array(length);
  if (signal.length > length) {
    out.set(signal.subarray(0, length));
  } else {
    out.set(signal);
  }
  return out;
}

// Precompute Hann window for N_FFT
const HANN_WINDOW = new Float32Array(N_FFT);
for (let i = 0; i < N_FFT; i += 1) {
  HANN_WINDOW[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N_FFT - 1)));
}

/** In-place iterative Cooley-Tukey radix-2 FFT (size must be power of two). */
function fftInPlace(real: Float32Array, imag: Float32Array): void {
  const n = real.length;
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      const ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const angleStep = (-2 * Math.PI) / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k += 1) {
        const angle = angleStep * k;
        const wr = Math.cos(angle);
        const wi = Math.sin(angle);
        const idx1 = start + k;
        const idx2 = idx1 + half;
        const xr = wr * real[idx2] - wi * imag[idx2];
        const xi = wr * imag[idx2] + wi * real[idx2];
        real[idx2] = real[idx1] - xr;
        imag[idx2] = imag[idx1] - xi;
        real[idx1] += xr;
        imag[idx1] += xi;
      }
    }
  }
}

function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

const filterbankCache = new Map<string, Float32Array[]>();

function getMelFilterbank(
  sampleRate: number,
  nFft: number = N_FFT,
  nMels: number = N_MELS,
): Float32Array[] {
  const key = `${sampleRate}_${nFft}_${nMels}`;
  const cached = filterbankCache.get(key);
  if (cached) return cached;

  const numBins = nFft / 2 + 1;
  const fMin = 0;
  const fMax = sampleRate / 2;
  const melMin = hzToMel(fMin);
  const melMax = hzToMel(fMax);

  const melPoints = new Float32Array(nMels + 2);
  for (let i = 0; i < melPoints.length; i += 1) {
    melPoints[i] = melToHz(melMin + ((melMax - melMin) * i) / (nMels + 1));
  }
  const bins = Array.from(melPoints, (hz) => Math.floor(((nFft + 1) * hz) / sampleRate));

  const filters: Float32Array[] = [];
  for (let m = 1; m <= nMels; m += 1) {
    const f = new Float32Array(numBins);
    const left = bins[m - 1];
    const center = bins[m];
    const right = bins[m + 1];
    if (center > left) {
      for (let k = left; k < center && k < numBins; k += 1) {
        if (k >= 0) f[k] = (k - left) / (center - left);
      }
    }
    if (right > center) {
      for (let k = center; k <= right && k < numBins; k += 1) {
        if (k >= 0) f[k] = (right - k) / (right - center);
      }
    }
    filters.push(f);
  }
  filterbankCache.set(key, filters);
  return filters;
}

/** Compute power Mel-spectrogram in dB (relative to peak, clamped to [-80, 0]). */
export function computeMelSpectrogram(
  audio: Float32Array,
  sampleRate: number,
  nMels: number = N_MELS,
): MelSpectrogramData {
  const signal = normalizeAudio(audio);
  const numBins = N_FFT / 2 + 1;
  const filters = getMelFilterbank(sampleRate, N_FFT, nMels);
  const frameCount = Math.max(1, Math.floor((signal.length - N_FFT) / HOP_LENGTH) + 1);
  const powerValues = new Float32Array(nMels * frameCount);
  const real = new Float32Array(N_FFT);
  const imag = new Float32Array(N_FFT);
  const magSq = new Float32Array(numBins);

  let maxPower = 1e-12;
  for (let t = 0; t < frameCount; t += 1) {
    const offset = t * HOP_LENGTH;
    real.fill(0);
    imag.fill(0);
    for (let i = 0; i < N_FFT; i += 1) {
      const sample = offset + i < signal.length ? signal[offset + i] : 0;
      real[i] = sample * HANN_WINDOW[i];
    }
    fftInPlace(real, imag);
    for (let k = 0; k < numBins; k += 1) {
      magSq[k] = real[k] * real[k] + imag[k] * imag[k];
    }
    for (let m = 0; m < nMels; m += 1) {
      const filter = filters[m];
      let energy = 0;
      for (let k = 0; k < numBins; k += 1) {
        if (filter[k] > 0) energy += magSq[k] * filter[k];
      }
      powerValues[m * frameCount + t] = energy;
      if (energy > maxPower) maxPower = energy;
    }
  }

  const valuesDb = new Float32Array(nMels * frameCount);
  const floorDb = -80;
  for (let i = 0; i < powerValues.length; i += 1) {
    const db = 10 * Math.log10(Math.max(powerValues[i], 1e-12) / maxPower);
    valuesDb[i] = Math.max(floorDb, Math.min(0, db));
  }

  return {
    bands: nMels,
    frames: frameCount,
    valuesDb,
    durationSeconds: signal.length / sampleRate,
  };
}

function meanAndStd(values: number[]): { mean: number; std: number } {
  if (values.length === 0) return { mean: 0, std: 0 };
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) sum += values[i];
  const mean = sum / values.length;
  let sq = 0;
  for (let i = 0; i < values.length; i += 1) {
    const d = values[i] - mean;
    sq += d * d;
  }
  return { mean, std: Math.sqrt(sq / values.length) };
}

/** Extract acoustic features mirroring gunshot-classifier/src/features.py plus anti-clap cues. */
export function extractAudioFeatures(
  audio: Float32Array,
  sampleRate: number = SAMPLE_RATE,
): AudioFeatures {
  const resampled = resampleLinear(audio, sampleRate, SAMPLE_RATE);
  const rawStats = computeRmsAndPeak(resampled);
  const rawPeakDbFs = linearToDbFs(rawStats.peak);

  // Locate loudest sample inside the original (unpadded) window for rolling-buffer deduplication.
  let loudestSampleIdx = 0;
  let loudestSampleAbs = 0;
  for (let i = 0; i < resampled.length; i += 1) {
    const a = Math.abs(resampled[i]);
    if (a > loudestSampleAbs) {
      loudestSampleAbs = a;
      loudestSampleIdx = i;
    }
  }
  const peakSampleRatio =
    resampled.length > 1 ? loudestSampleIdx / (resampled.length - 1) : 0;

  const signal = normalizeAudio(padOrTrim(resampled, CLIP_SAMPLES));

  const numBins = N_FFT / 2 + 1;
  const freqStep = SAMPLE_RATE / N_FFT;
  const filters = getMelFilterbank(SAMPLE_RATE, N_FFT, N_MELS);
  const frameCount = Math.max(1, Math.floor((signal.length - N_FFT) / HOP_LENGTH) + 1);

  const real = new Float32Array(N_FFT);
  const imag = new Float32Array(N_FFT);
  const mag = new Float32Array(numBins);
  const power = new Float32Array(numBins);

  const frameRms: number[] = [];
  const centroids: number[] = [];
  const rolloffs: number[] = [];
  const bandwidths: number[] = [];
  const flatnesses: number[] = [];
  const zcrs: number[] = [];
  const melFrames: number[][] = Array.from({ length: N_MELS }, () => []);
  const mfccFrames: number[][] = Array.from({ length: N_MFCC }, () => []);

  let totalEnergy = 0;
  let lowFreqEnergy = 0;
  let midLowEnergy = 0;
  let clapBandEnergy = 0;
  let highFreqEnergy = 0;

  for (let t = 0; t < frameCount; t += 1) {
    const offset = t * HOP_LENGTH;
    let rmsSq = 0;
    let zc = 0;
    let prev = 0;

    for (let i = 0; i < N_FFT; i += 1) {
      const sample = offset + i < signal.length ? signal[offset + i] : 0;
      rmsSq += sample * sample;
      if (i > 0 && ((sample >= 0 && prev < 0) || (sample < 0 && prev >= 0))) {
        zc += 1;
      }
      prev = sample;
      real[i] = sample * HANN_WINDOW[i];
      imag[i] = 0;
    }

    frameRms.push(Math.sqrt(rmsSq / N_FFT));
    zcrs.push(zc / N_FFT);

    fftInPlace(real, imag);

    let magSum = 0;
    let weightedFreqSum = 0;
    let logMagSum = 0;
    let powerSum = 0;

    for (let k = 0; k < numBins; k += 1) {
      const p = real[k] * real[k] + imag[k] * imag[k];
      const m = Math.sqrt(p);
      power[k] = p;
      mag[k] = m;
      const freq = k * freqStep;
      magSum += m;
      powerSum += p;
      weightedFreqSum += freq * m;
      logMagSum += Math.log(Math.max(m, 1e-10));
      totalEnergy += p;
      if (freq < 200) {
        lowFreqEnergy += p;
      } else if (freq < 1000) {
        midLowEnergy += p;
      } else if (freq < 4000) {
        clapBandEnergy += p;
      } else {
        highFreqEnergy += p;
      }
    }

    const centroid = magSum > 1e-12 ? weightedFreqSum / magSum : 0;
    centroids.push(centroid);

    let bwNum = 0;
    let cumulativePower = 0;
    let rolloffHz = 0;
    const rolloffTarget = 0.85 * powerSum;
    let foundRolloff = false;
    for (let k = 0; k < numBins; k += 1) {
      const freq = k * freqStep;
      const diff = freq - centroid;
      bwNum += mag[k] * diff * diff;
      cumulativePower += power[k];
      if (!foundRolloff && cumulativePower >= rolloffTarget) {
        rolloffHz = freq;
        foundRolloff = true;
      }
    }
    bandwidths.push(magSum > 1e-12 ? Math.sqrt(bwNum / magSum) : 0);
    rolloffs.push(rolloffHz);

    const geomMean = Math.exp(logMagSum / numBins);
    const arithMean = magSum / numBins;
    flatnesses.push(arithMean > 1e-12 ? geomMean / arithMean : 0);

    const logMels = new Float32Array(N_MELS);
    for (let m = 0; m < N_MELS; m += 1) {
      const filter = filters[m];
      let energy = 0;
      for (let k = 0; k < numBins; k += 1) {
        if (filter[k] > 0) energy += power[k] * filter[k];
      }
      melFrames[m].push(energy);
      logMels[m] = Math.log(Math.max(energy, 1e-10));
    }

    // DCT-II for 13 MFCC coefficients
    const norm = Math.sqrt(2 / N_MELS);
    for (let c = 0; c < N_MFCC; c += 1) {
      let sum = 0;
      for (let m = 0; m < N_MELS; m += 1) {
        sum += logMels[m] * Math.cos((Math.PI * c * (m + 0.5)) / N_MELS);
      }
      mfccFrames[c].push(norm * sum * (c === 0 ? Math.SQRT1_2 : 1));
    }
  }

  let peakIdx = 0;
  let peakRms = 0;
  let rmsSum = 0;
  for (let i = 0; i < frameRms.length; i += 1) {
    rmsSum += frameRms[i];
    if (frameRms[i] > peakRms) {
      peakRms = frameRms[i];
      peakIdx = i;
    }
  }
  const meanRms = rmsSum / Math.max(1, frameRms.length);
  const envThreshold = peakRms * 0.1;
  const activeThreshold = peakRms * 0.15;

  let activeCount = 0;
  for (let i = 0; i < frameRms.length; i += 1) {
    if (frameRms[i] >= activeThreshold) activeCount += 1;
  }
  const activeFramesRatio = activeCount / Math.max(1, frameRms.length);

  let attackFrames = 0;
  for (let i = peakIdx; i >= 0; i -= 1) {
    if (frameRms[i] <= envThreshold) {
      attackFrames = peakIdx - i;
      break;
    }
  }
  const attackTimeSeconds = peakRms <= 1e-8 ? 0 : (attackFrames * HOP_LENGTH) / SAMPLE_RATE;

  let decayFrames = frameRms.length - peakIdx - 1;
  for (let i = peakIdx; i < frameRms.length; i += 1) {
    if (frameRms[i] <= envThreshold) {
      decayFrames = i - peakIdx;
      break;
    }
  }
  const decayTimeSeconds = peakRms <= 1e-8 ? 0 : (decayFrames * HOP_LENGTH) / SAMPLE_RATE;

  const invEnergy = totalEnergy > 1e-12 ? 1 / totalEnergy : 0;
  const energyShareBelow200Hz = lowFreqEnergy * invEnergy;
  const energyShare200To1kHz = midLowEnergy * invEnergy;
  const energyShare1kTo4kHz = clapBandEnergy * invEnergy;
  const energyShareAbove4kHz = highFreqEnergy * invEnergy;

  const spectralCentroidHz = meanAndStd(centroids).mean;
  const spectralRolloffHz = meanAndStd(rolloffs).mean;
  const spectralBandwidthHz = meanAndStd(bandwidths).mean;
  const spectralFlatness = meanAndStd(flatnesses).mean;
  const zeroCrossingRate = meanAndStd(zcrs).mean;
  const peakToMeanRmsRatio = peakRms / (meanRms + 1e-8);

  // Measure how strongly the window resembles a hand clap, finger snap, knock, or click:
  // mid-high concentration (1-4 kHz), weak sub-bass (< 200 Hz), very brief isolated spike.
  let clapScore = 0;
  if (energyShare1kTo4kHz > 0.42) clapScore += 0.35;
  if (energyShareBelow200Hz < 0.1) clapScore += 0.28;
  else if (energyShareBelow200Hz < 0.16) clapScore += 0.12;
  if (decayTimeSeconds < 0.14) clapScore += 0.22;
  else if (decayTimeSeconds < 0.22) clapScore += 0.1;
  if (activeFramesRatio < 0.12) clapScore += 0.15;
  if (peakToMeanRmsRatio > 3.0 && energyShareAbove4kHz < 0.08 && energyShareBelow200Hz < 0.12) {
    clapScore += 0.15;
  }
  const clapLikeness = Math.min(1, clapScore);

  const mfccMean: number[] = [];
  const mfccStd: number[] = [];
  for (let c = 0; c < N_MFCC; c += 1) {
    const s = meanAndStd(mfccFrames[c]);
    mfccMean.push(s.mean);
    mfccStd.push(s.std);
  }
  const melMean = melFrames.map((arr) => meanAndStd(arr).mean);

  return {
    rms: rawStats.rms,
    peak: rawStats.peak,
    rawPeakDbFs,
    peakToMeanRmsRatio,
    attackTimeSeconds,
    decayTimeSeconds,
    activeFramesRatio,
    energyShareBelow200Hz,
    energyShare200To1kHz,
    energyShare1kTo4kHz,
    energyShareAbove4kHz,
    spectralCentroidHz,
    spectralRolloffHz,
    spectralBandwidthHz,
    spectralFlatness,
    zeroCrossingRate,
    clapLikeness,
    peakSampleRatio,
    mfccMean,
    mfccStd,
    melMean,
  };
}

function softmax(logits: Record<SoundClass, number>): Record<SoundClass, number> {
  const values = CLASS_NAMES.map((name) => logits[name]);
  const maxLogit = Math.max(...values);
  const exps = CLASS_NAMES.map((name) => Math.exp(logits[name] - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return {
    gunshot: exps[0] / sum,
    explosion: exps[1] / sum,
    vehicle: exps[2] / sum,
    ambient: exps[3] / sum,
  };
}

/** Match plain-English prediction wording from gunshot-classifier/src/predict.py. */
export function formatPrediction(label: SoundClass, confidence: number): string {
  if (confidence < 0.5) {
    return `I'm not sure; the strongest match is ${label} (${Math.round(confidence * 100)}% confidence).`;
  }
  const reasons: Record<SoundClass, string> = {
    gunshot: 'it hits suddenly and fades almost instantly.',
    explosion: 'it has a broad burst with a longer, lower-frequency decay.',
    vehicle: 'it matches the learned engine, road, or horn sound patterns.',
    ambient: 'it matches learned ordinary sounds and non-target hard negatives.',
  };
  return `I think this is a ${label} (${Math.round(confidence * 100)}% confident). Why: ${reasons[label]}`;
}

/**
 * Conservative client-side acoustic scorer over extracted DSP features.
 * Combines raw loudness gating, multi-band energy balance, envelope decay,
 * and clap/knock rejection to sharply reduce false positives.
 */
function scoreFeatures(
  features: AudioFeatures,
  minAlertPeakDbFs: number = DEFAULT_MIN_ALERT_PEAK_DBFS,
): {
  probs: Record<SoundClass, number>;
  filteredAsTransient: boolean;
  filterReason?: string;
} {
  const crest = features.peakToMeanRmsRatio;
  const attack = features.attackTimeSeconds;
  const decay = features.decayTimeSeconds;
  const lowShare = features.energyShareBelow200Hz;
  const midLowShare = features.energyShare200To1kHz;
  const clapBand = features.energyShare1kTo4kHz;
  const highShare = features.energyShareAbove4kHz;
  const centroid = features.spectralCentroidHz;
  const flatness = features.spectralFlatness;
  const zcr = features.zeroCrossingRate;
  const activeRatio = features.activeFramesRatio;
  const rawDb = features.rawPeakDbFs;
  const clapLike = features.clapLikeness;

  const isLoudEnough = rawDb >= minAlertPeakDbFs && features.rms >= 0.032;
  const isImpulsive = crest >= 3.5 && attack <= 0.1;
  const looksLikeClapOrTap =
    isImpulsive &&
    (clapLike >= 0.55 ||
      (clapBand > 0.45 && lowShare < 0.12) ||
      (decay < 0.1 && lowShare < 0.12) ||
      (activeRatio < 0.09 && lowShare < 0.15));

  // Conservative baseline prior so uncertain audio defaults to ambient, not threat.
  let gunshot = -1.2;
  let explosion = -1.4;
  let vehicle = 0.2;
  let ambient = 2.6;

  // Gunshot: requires loud broadband impulse + meaningful low/mid punch + non-trivial tail.
  const hasGunshotBody = lowShare >= 0.1 || midLowShare >= 0.3;
  const hasBroadbandCrack = flatness >= 0.09 && highShare >= 0.06;
  const hasBlastTail = decay >= 0.1 && decay <= 1.25;
  if (isLoudEnough && isImpulsive && hasGunshotBody && hasBroadbandCrack && hasBlastTail && !looksLikeClapOrTap) {
    gunshot = 1.6;
    if (crest >= 4.2) gunshot += Math.min(1.6, (crest - 4.2) * 0.35);
    if (rawDb >= minAlertPeakDbFs + 4) gunshot += 0.6;
    if (lowShare >= 0.14 && lowShare <= 0.42) gunshot += 0.55;
    if (highShare >= 0.12) gunshot += 0.45;
    if (decay >= 0.15 && decay <= 0.7) gunshot += 0.45;
  } else if (isImpulsive && !looksLikeClapOrTap && hasGunshotBody && hasBlastTail) {
    // Possible distant/moderate impulsive sound — still well below alert threshold.
    gunshot = 0.4;
  }

  // Explosion: requires loud, heavy sub-bass boom with sustained rumble decay.
  const hasExplosionBoom = lowShare >= 0.38 && clapBand < 0.35;
  const hasExplosionTail = decay >= 0.45;
  if (
    isLoudEnough &&
    features.rms >= 0.05 &&
    hasExplosionBoom &&
    hasExplosionTail &&
    (centroid <= 1800 || lowShare >= 0.55)
  ) {
    explosion = 1.8;
    explosion += Math.min(1.8, (lowShare - 0.38) * 4.0);
    if (crest >= 2.2) explosion += Math.min(1.0, (crest - 2.2) * 0.3);
    if (decay >= 0.8) explosion += 0.5;
    if (rawDb >= minAlertPeakDbFs + 4) explosion += 0.5;
  } else if (lowShare >= 0.32 && decay >= 0.35 && (centroid <= 1800 || lowShare >= 0.55)) {
    explosion = 0.3;
  }

  // Vehicle: steady energy (low crest), dominant low/mid-low engine band.
  if (crest < 2.8) vehicle += 1.6;
  if (lowShare + midLowShare > 0.55 && crest < 2.8) vehicle += 1.5;
  else if (lowShare > 0.2 && lowShare < 0.78) vehicle += 0.9;
  if (centroid > 140 && centroid < 1600) vehicle += 0.7;
  if (zcr < 0.16 && lowShare > 0.5) vehicle += 0.4;
  if (decay > 0.9) vehicle += 0.45;

  // Ambient: reward quiet, steady, speech-like, or clap/snap/tap transients.
  if (crest < 2.8 && lowShare + midLowShare <= 0.55) ambient += 0.6;
  if (features.rms < 0.03) ambient += 0.9;
  if (looksLikeClapOrTap) ambient += 1.8;
  if (rawDb < minAlertPeakDbFs) ambient += 0.9;
  if (centroid > 450 && centroid < 3400 && lowShare < 0.25) ambient += 0.45;

  let filteredAsTransient = false;
  let filterReason: string | undefined;
  if (looksLikeClapOrTap) {
    filteredAsTransient = true;
    filterReason =
      'Filtered brief mid-high transient (typical of a hand clap, finger snap, or knock — weak sub-bass and very short tail).';
  } else if (isImpulsive && !isLoudEnough) {
    filteredAsTransient = true;
    filterReason = `Filtered impulse below loudness gate (${rawDb.toFixed(1)} dBFS < ${minAlertPeakDbFs.toFixed(1)} dBFS).`;
  }

  return {
    probs: softmax({ gunshot, explosion, vehicle, ambient }),
    filteredAsTransient,
    filterReason,
  };
}

export function classifyAudioClip(
  audio: Float32Array,
  sampleRate: number,
  options?: { minAlertPeakDbFs?: number },
): ClassificationResult {
  const minAlertPeakDbFs = options?.minAlertPeakDbFs ?? DEFAULT_MIN_ALERT_PEAK_DBFS;
  const signal = resampleLinear(audio, sampleRate, SAMPLE_RATE);
  if (signal.length === 0) {
    throw new Error('The audio signal is empty.');
  }
  if (isNearSilent(signal)) {
    return {
      label: 'ambient',
      confidence: 0,
      probabilities: { gunshot: 0, explosion: 0, vehicle: 0, ambient: 1 },
      message: 'Near-silent audio was skipped before feature normalization.',
      isSilent: true,
      features: null,
    };
  }

  const maxSamples = MAX_ANALYSIS_SECONDS * SAMPLE_RATE;
  const bounded = signal.length > maxSamples ? signal.subarray(0, maxSamples) : signal;
  const stride = Math.max(1, Math.floor(1.5 * SAMPLE_RATE));
  const starts: number[] = [];

  if (bounded.length <= CLIP_SAMPLES) {
    starts.push(0);
  } else {
    for (let s = 0; s <= bounded.length - CLIP_SAMPLES; s += stride) {
      starts.push(s);
    }
    const last = bounded.length - CLIP_SAMPLES;
    if (starts[starts.length - 1] !== last) {
      starts.push(last);
    }
  }

  const probTotals: Record<SoundClass, number> = {
    gunshot: 0,
    explosion: 0,
    vehicle: 0,
    ambient: 0,
  };
  let bestWindowFeatures: AudioFeatures | null = null;
  let bestWindowPeak = -1;
  let anyFiltered = false;
  let filterReason: string | undefined;

  for (const start of starts) {
    const chunk = padOrTrim(bounded.subarray(start, start + CLIP_SAMPLES), CLIP_SAMPLES);
    const features = extractAudioFeatures(chunk, SAMPLE_RATE);
    if (features.peak > bestWindowPeak) {
      bestWindowPeak = features.peak;
      bestWindowFeatures = features;
    }
    const scored = scoreFeatures(features, minAlertPeakDbFs);
    if (scored.filteredAsTransient) {
      anyFiltered = true;
      filterReason = scored.filterReason;
    }
    for (const name of CLASS_NAMES) {
      probTotals[name] += scored.probs[name];
    }
  }

  const probabilities: Record<SoundClass, number> = {
    gunshot: probTotals.gunshot / starts.length,
    explosion: probTotals.explosion / starts.length,
    vehicle: probTotals.vehicle / starts.length,
    ambient: probTotals.ambient / starts.length,
  };

  let bestLabel: SoundClass = 'ambient';
  let bestConf = -1;
  for (const name of CLASS_NAMES) {
    if (probabilities[name] > bestConf) {
      bestConf = probabilities[name];
      bestLabel = name;
    }
  }

  const showFilter = anyFiltered && !ALERT_CLASSES.has(bestLabel);

  return {
    label: bestLabel,
    confidence: bestConf,
    probabilities,
    message: showFilter && filterReason ? `${formatPrediction(bestLabel, bestConf)} ${filterReason}` : formatPrediction(bestLabel, bestConf),
    isSilent: false,
    filteredAsTransient: showFilter,
    filterReason: showFilter ? filterReason : undefined,
    features: bestWindowFeatures,
  };
}

/** Split recording into overlapping 3 s windows (1 s hop) like public_app.py. */
export function analyzeRecordingWindows(
  audio: Float32Array,
  sampleRate: number,
  options?: { minAlertPeakDbFs?: number },
): { rows: WindowAnalysisRow[]; durationSeconds: number } {
  const signal = resampleLinear(audio, sampleRate, SAMPLE_RATE);
  const maxSamples = MAX_ANALYSIS_SECONDS * SAMPLE_RATE;
  const bounded = signal.length > maxSamples ? signal.subarray(0, maxSamples) : signal;
  const durationSeconds = bounded.length / SAMPLE_RATE;
  const windowSamples = Math.floor(CLIP_SECONDS * SAMPLE_RATE);
  const hopSamples = Math.floor(HOP_SECONDS * SAMPLE_RATE);

  const starts: number[] = [];
  if (bounded.length <= windowSamples) {
    starts.push(0);
  } else {
    for (let s = 0; s <= bounded.length - windowSamples; s += hopSamples) {
      starts.push(s);
    }
    const last = bounded.length - windowSamples;
    if (starts[starts.length - 1] !== last) {
      starts.push(last);
    }
  }

  const rows: WindowAnalysisRow[] = starts.map((start) => {
    const chunk = bounded.subarray(start, Math.min(start + windowSamples, bounded.length));
    const startSeconds = start / SAMPLE_RATE;
    const endSeconds = Math.min(startSeconds + CLIP_SECONDS, durationSeconds);
    const { rms, peak } = computeRmsAndPeak(chunk);
    if (rms < QUIET_RMS && peak < QUIET_PEAK) {
      return {
        startSeconds,
        endSeconds,
        windowLabel: `${startSeconds.toFixed(0)}-${endSeconds.toFixed(0)} s`,
        label: 'silence',
        confidence: 0,
        rms,
        peak,
      };
    }
    const result = classifyAudioClip(chunk, SAMPLE_RATE, options);
    return {
      startSeconds,
      endSeconds,
      windowLabel: `${startSeconds.toFixed(0)}-${endSeconds.toFixed(0)} s`,
      label: result.label,
      confidence: result.confidence,
      rms,
      peak,
    };
  });

  return { rows, durationSeconds };
}

/** Find alert if gunshot/explosion meets threshold on consecutive windows (public_app.py). */
export function findWindowAlert(
  rows: WindowAnalysisRow[],
  threshold: number,
): WindowAnalysisRow | null {
  const needed = rows.length >= 2 ? 2 : 1;
  let streak = 0;
  for (const row of rows) {
    const hit = ALERT_CLASSES.has(row.label) && row.confidence >= threshold;
    streak = hit ? streak + 1 : 0;
    if (streak >= needed) {
      return row;
    }
  }
  return null;
}

/** Encode mono Float32Array samples into a 16-bit PCM WAV data URL for alert playback/review. */
export function encodeWavDataUrl(samples: Float32Array, sampleRate: number = SAMPLE_RATE): string {
  const length = samples.length;
  const buffer = new ArrayBuffer(44 + length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, length * 2, true);

  let offset = 44;
  for (let i = 0; i < length; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return `data:audio/wav;base64,${btoa(binary)}`;
}
