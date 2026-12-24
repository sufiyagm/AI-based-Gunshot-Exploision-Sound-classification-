import React, { useEffect, useState } from 'react';
import type { Esc50Report } from '../types';

export const ReportTab: React.FC = () => {
  const [report, setReport] = useState<Esc50Report | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/reports/esc50')
      .then(async (res) => {
        if (!res.ok) throw new Error('Could not load ESC-50 evaluation report.');
        return (await res.json()) as Esc50Report;
      })
      .then((data) => {
        if (active) setReport(data);
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : 'Failed to load report.');
        }
      });
    return () => {
      active = false;
    };
  }, []);

  if (error) {
    return <div className="notice notice-error">{error}</div>;
  }
  if (!report) {
    return <p className="caption">Loading preserved ESC-50 evaluation metrics...</p>;
  }

  const maxCount = Math.max(
    1,
    ...report.confusionMatrix.rows.flatMap((row) => row.counts),
  );

  return (
    <div>
      <p className="caption">
        Preserved evaluation results exported from the repository&apos;s{' '}
        <code>reports/esc50_classification_report.csv</code>,{' '}
        <code>reports/esc50_confusion_matrix.csv</code>, and{' '}
        <code>features/esc50_features.csv</code>.
      </p>

      <div className="metrics-grid" style={{ marginTop: '1rem' }}>
        <div className="metric-card">
          <div className="metric-label">Baseline Accuracy</div>
          <div className="metric-value">{(report.accuracy * 100).toFixed(1)}%</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Total Clips</div>
          <div className="metric-value">{report.totalClips}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Train Split</div>
          <div className="metric-value">{report.trainClips}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Held-out Test Split</div>
          <div className="metric-value">{report.testClips}</div>
        </div>
      </div>

      <h2 className="section-title">Per-class classification report</h2>
      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Class</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-score</th>
              <th>Support</th>
            </tr>
          </thead>
          <tbody>
            {report.classificationReport.map((row) => (
              <tr key={row.label}>
                <td>{row.label}</td>
                <td>{(row.precision * 100).toFixed(1)}%</td>
                <td>{(row.recall * 100).toFixed(1)}%</td>
                <td>{(row.f1Score * 100).toFixed(1)}%</td>
                <td>{row.support.toFixed(0)}</td>
              </tr>
            ))}
            <tr style={{ fontWeight: 600, background: '#f8fafc' }}>
              <td>macro avg</td>
              <td>{(report.macroAvg.precision * 100).toFixed(1)}%</td>
              <td>{(report.macroAvg.recall * 100).toFixed(1)}%</td>
              <td>{(report.macroAvg.f1Score * 100).toFixed(1)}%</td>
              <td>{report.macroAvg.support.toFixed(0)}</td>
            </tr>
            <tr style={{ fontWeight: 600, background: '#f8fafc' }}>
              <td>weighted avg</td>
              <td>{(report.weightedAvg.precision * 100).toFixed(1)}%</td>
              <td>{(report.weightedAvg.recall * 100).toFixed(1)}%</td>
              <td>{(report.weightedAvg.f1Score * 100).toFixed(1)}%</td>
              <td>{report.weightedAvg.support.toFixed(0)}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h2 className="section-title">Confusion matrix (held-out test split)</h2>
      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Actual \ Predicted</th>
              {report.confusionMatrix.labels.map((label) => (
                <th key={label} style={{ textAlign: 'center' }}>
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {report.confusionMatrix.rows.map((row) => (
              <tr key={row.actual}>
                <td style={{ fontWeight: 600 }}>{row.actual}</td>
                {row.counts.map((count, idx) => {
                  const intensity = count / maxCount;
                  const bg =
                    count === 0
                      ? '#ffffff'
                      : `rgba(65, 105, 161, ${(0.12 + intensity * 0.72).toFixed(2)})`;
                  const color = intensity > 0.55 ? '#ffffff' : '#0f172a';
                  return (
                    <td
                      key={`${row.actual}-${report.confusionMatrix.labels[idx]}`}
                      className="matrix-cell"
                      style={{ background: bg, color }}
                    >
                      {count}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2 className="section-title">Dataset feature averages</h2>
      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Category</th>
              <th>Clips</th>
              <th>Train</th>
              <th>Test</th>
              <th>Mean centroid</th>
              <th>Mean ZCR</th>
              <th>Mean RMS</th>
            </tr>
          </thead>
          <tbody>
            {report.featureSummary.map((item) => (
              <tr key={item.category}>
                <td>{item.category}</td>
                <td>{item.count}</td>
                <td>{item.trainCount}</td>
                <td>{item.testCount}</td>
                <td>{item.centroidMeanHz.toFixed(1)} Hz</td>
                <td>{item.zcrMean.toFixed(4)}</td>
                <td>{item.rmsMean.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
