import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

type AlertStatus = 'Pending' | 'Acknowledged' | 'Dismissed';
type AlertCategory = 'gunshot' | 'explosion';

interface DetectionRecord {
  id: string;
  timestamp: string;
  category: AlertCategory;
  confidence: number;
  status: AlertStatus;
  source: 'live' | 'recording' | 'upload';
  audioFile: string;
  audioDataUrl?: string;
}

const VALID_CATEGORIES = new Set<string>(['gunshot', 'explosion']);
const VALID_STATUSES = new Set<string>(['Acknowledged', 'Dismissed']);
const VALID_SOURCES = new Set<string>(['live', 'recording', 'upload']);

// In-memory store replacing reports/detections.csv (ephemeral container filesystem).
const detections: DetectionRecord[] = [];
const MAX_DETECTIONS = 200;

const esc50ReportPath = path.join(__dirname, 'server', 'data', 'esc50Report.json');

function loadEsc50Report(): unknown {
  if (!fs.existsSync(esc50ReportPath)) {
    return null;
  }
  return JSON.parse(fs.readFileSync(esc50ReportPath, 'utf-8'));
}

async function createApp() {
  const app = express();
  app.use(express.json({ limit: '6mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      runtime: 'node',
      detectionsCount: detections.length,
    });
  });

  app.get('/api/config', (_req, res) => {
    res.json({
      sampleRate: 22050,
      clipSeconds: 3.0,
      hopSeconds: 1.0,
      classNames: ['gunshot', 'explosion', 'vehicle', 'ambient'],
      alertClasses: ['gunshot', 'explosion'],
      targetRms: 0.1,
      silenceRmsThreshold: 0.008,
      quietRms: 0.012,
      quietPeak: 0.12,
      minAlertPeakDbFs: -8,
      alertConfidenceThreshold: 0.8,
      alertConsecutiveWindows: 2,
      alertCooldownSeconds: 15.0,
      nMfcc: 13,
      nMels: 32,
      nFft: 2048,
      hopLength: 512,
      featureCount: 119,
    });
  });

  app.get('/api/detections', (_req, res) => {
    res.json({ detections });
  });

  app.post('/api/detections', (req, res) => {
    const body = req.body ?? {};
    const category = String(body.category ?? '').toLowerCase();
    const confidence = Number(body.confidence);
    const source = String(body.source ?? 'live').toLowerCase();

    if (!VALID_CATEGORIES.has(category)) {
      res.status(400).json({ error: 'Only gunshot and explosion categories can raise alerts.' });
      return;
    }
    if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
      res.status(400).json({ error: 'Confidence must be a number between 0 and 1.' });
      return;
    }
    if (!VALID_SOURCES.has(source)) {
      res.status(400).json({ error: 'Invalid detection source.' });
      return;
    }

    const now = new Date();
    const id = crypto.randomUUID().replace(/-/g, '');
    const stamp = now
      .toISOString()
      .replace(/[-:]/g, '')
      .replace('T', '_')
      .slice(0, 15);
    const audioFile = `detections/${stamp}_${category}_${id.slice(0, 8)}.wav`;

    let audioDataUrl: string | undefined;
    if (
      typeof body.audioDataUrl === 'string' &&
      body.audioDataUrl.startsWith('data:audio/') &&
      body.audioDataUrl.length < 4_500_000
    ) {
      audioDataUrl = body.audioDataUrl;
    }

    const record: DetectionRecord = {
      id,
      timestamp: now.toISOString(),
      category: category as AlertCategory,
      confidence,
      status: 'Pending',
      source: source as DetectionRecord['source'],
      audioFile,
      audioDataUrl,
    };

    detections.unshift(record);
    if (detections.length > MAX_DETECTIONS) {
      detections.length = MAX_DETECTIONS;
    }

    res.status(201).json({ detection: record });
  });

  app.patch('/api/detections/:id', (req, res) => {
    const id = String(req.params.id ?? '');
    const status = String(req.body?.status ?? '');
    if (!VALID_STATUSES.has(status)) {
      res.status(400).json({ error: 'Alert status must be Acknowledged or Dismissed.' });
      return;
    }
    const found = detections.find((entry) => entry.id === id);
    if (!found) {
      res.status(404).json({ error: `Alert ${id} was not found.` });
      return;
    }
    found.status = status as AlertStatus;
    res.json({ detection: found });
  });

  app.post('/api/detections/acknowledge-all', (_req, res) => {
    let updated = 0;
    for (const entry of detections) {
      if (entry.status === 'Pending') {
        entry.status = 'Acknowledged';
        updated += 1;
      }
    }
    res.json({ updated, detections });
  });

  app.get('/api/reports/esc50', (_req, res) => {
    const report = loadEsc50Report();
    if (!report) {
      res.status(404).json({ error: 'ESC-50 report data is not available.' });
      return;
    }
    res.json(report);
  });

  // Legacy Python CLI / upload endpoints are not executed in the Node.js runtime.
  app.all('/api/*', (_req, res) => {
    res.status(501).json({ error: 'Endpoint not available in the Node.js migration.' });
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (isProd) {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, allowedHosts: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`Acoustic Threat Detection server running at http://0.0.0.0:${port}`);
  });
}

createApp().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
