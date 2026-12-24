export type SoundClass = 'gunshot' | 'explosion' | 'vehicle' | 'ambient';
export type AlertClass = 'gunshot' | 'explosion';
export type AlertStatus = 'Pending' | 'Acknowledged' | 'Dismissed';
export type WindowClass = SoundClass | 'silence';

export interface DetectionRecord {
  id: string;
  timestamp: string;
  category: AlertClass;
  confidence: number;
  status: AlertStatus;
  source: 'live' | 'recording' | 'upload';
  audioFile: string;
  audioDataUrl?: string;
}

export interface AudioFeatures {
  rms: number;
  peak: number;
  rawPeakDbFs: number;
  peakToMeanRmsRatio: number;
  attackTimeSeconds: number;
  decayTimeSeconds: number;
  activeFramesRatio: number;
  energyShareBelow200Hz: number;
  energyShare200To1kHz: number;
  energyShare1kTo4kHz: number;
  energyShareAbove4kHz: number;
  spectralCentroidHz: number;
  spectralRolloffHz: number;
  spectralBandwidthHz: number;
  spectralFlatness: number;
  zeroCrossingRate: number;
  clapLikeness: number;
  peakSampleRatio: number;
  mfccMean: number[];
  mfccStd: number[];
  melMean: number[];
}

export interface ClassificationResult {
  label: SoundClass;
  confidence: number;
  probabilities: Record<SoundClass, number>;
  message: string;
  isSilent: boolean;
  filteredAsTransient?: boolean;
  filterReason?: string;
  features: AudioFeatures | null;
}

export interface WindowAnalysisRow {
  startSeconds: number;
  endSeconds: number;
  windowLabel: string;
  label: WindowClass;
  confidence: number;
  rms: number;
  peak: number;
}

export interface MelSpectrogramData {
  bands: number;
  frames: number;
  /** Row-major array of length bands * frames in decibels relative to max ([-80, 0]). */
  valuesDb: Float32Array;
  durationSeconds: number;
}

export interface Esc50Report {
  dataset: string;
  modelFile: string;
  totalClips: number;
  trainClips: number;
  testClips: number;
  accuracy: number;
  macroAvg: {
    label: string;
    precision: number;
    recall: number;
    f1Score: number;
    support: number;
  };
  weightedAvg: {
    label: string;
    precision: number;
    recall: number;
    f1Score: number;
    support: number;
  };
  classificationReport: Array<{
    label: string;
    precision: number;
    recall: number;
    f1Score: number;
    support: number;
  }>;
  confusionMatrix: {
    labels: string[];
    rows: Array<{
      actual: string;
      counts: number[];
    }>;
  };
  featureSummary: Array<{
    category: string;
    count: number;
    trainCount: number;
    testCount: number;
    centroidMeanHz: number;
    zcrMean: number;
    rmsMean: number;
  }>;
}
