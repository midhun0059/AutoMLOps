import React, { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Activity, AlertTriangle, RefreshCw } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { deploymentsApi, extractError } from '../api/client';
import MetricCard from '../components/MetricCard';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

export default function MonitoringPage() {
  const [searchParams] = useSearchParams();
  const { addToast } = useToast();
  const [deployments, setDeployments] = useState([]);
  const [selectedId, setSelectedId] = useState(searchParams.get('deployment') || '');
  const [monitoring, setMonitoring] = useState(null);
  const [logs, setLogs] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    deploymentsApi
      .list({ page_size: 50 })
      .then((res) => {
        const items = res.items || [];
        setDeployments(items);
        if (!selectedId && items.length > 0) {
          setSelectedId(String(items[0].id));
        } else if (items.length === 0) {
          setLoading(false);
        }
      })
      .catch((err) => {
        addToast(extractError(err, 'Failed to load deployments'), 'error');
        setLoading(false);
      });
  }, []);

  const loadMonitoring = async (id) => {
    if (!id) return;
    setLoading(true);
    try {
      const [mon, logRes] = await Promise.all([
        deploymentsApi.monitoring(Number(id), { window: 150 }),
        deploymentsApi.logs(Number(id), { page: 1, page_size: 25 }),
      ]);
      setMonitoring(mon);
      setLogs(logRes.items || []);
    } catch (err) {
      addToast(extractError(err, 'Failed to load monitoring data'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedId) loadMonitoring(selectedId);
  }, [selectedId]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <Activity className="w-6 h-6 text-indigo-400" />
            Model Monitoring, Latency & Data Drift
          </h1>
          <p className="text-sm text-slate-400">
            Track prediction logs, p50/p95 latency percentiles, error rates, and statistical feature drift (PSI)
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            className="input w-64"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
          >
            {deployments.length === 0 && <option value="">No deployments</option>}
            {deployments.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} (v{d.version_number})
              </option>
            ))}
          </select>
          <button
            onClick={() => loadMonitoring(selectedId)}
            disabled={!selectedId}
            className="btn-secondary"
          >
            <RefreshCw className="w-4 h-4" /> Refresh
          </button>
        </div>
      </div>

      {loading ? (
        <div className="text-slate-400 py-10 text-center">Loading telemetry...</div>
      ) : !monitoring ? (
        <div className="card p-8 text-center text-sm text-slate-400">
          Deploy a model and send predictions to inspect monitoring metrics and drift indicators.
        </div>
      ) : (
        <div className="space-y-6">
          {monitoring.alerts?.length > 0 && (
            <div className="p-4 rounded-xl bg-rose-500/15 border border-rose-500/30 space-y-1">
              <p className="text-sm font-semibold text-rose-200 flex items-center gap-2">
                <AlertTriangle className="w-4 h-4" /> Active Monitoring Alerts
              </p>
              {monitoring.alerts.map((a, i) => (
                <p key={i} className="text-xs text-rose-300">
                  • {a}
                </p>
              ))}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard
              title="Total Predictions"
              value={monitoring.error_stats.total_requests}
              subtitle={`Error rate: ${(monitoring.error_stats.error_rate * 100).toFixed(1)}%`}
              accent="indigo"
            />
            <MetricCard
              title="p50 / p95 Latency"
              value={`${monitoring.latency_stats.p50_ms} / ${monitoring.latency_stats.p95_ms} ms`}
              subtitle={`SLA target: ${monitoring.latency_stats.sla_ms} ms`}
              accent="emerald"
            />
            <MetricCard
              title="Max Latency"
              value={`${monitoring.latency_stats.max_ms} ms`}
              subtitle={`Mean: ${monitoring.latency_stats.avg_ms} ms`}
              accent="cyan"
            />
            <MetricCard
              title="Overall Data Drift"
              value={monitoring.drift_report.overall_drift_score}
              subtitle={`Severity: ${monitoring.drift_report.severity} (${monitoring.drift_report.sample_count} samples)`}
              accent={
                monitoring.drift_report.severity === 'critical'
                  ? 'rose'
                  : monitoring.drift_report.severity === 'warning'
                  ? 'amber'
                  : 'emerald'
              }
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="card p-4">
              <h2 className="font-semibold text-white mb-3">Latency & Per-Request Drift Trend</h2>
              {monitoring.telemetry_series.length > 0 ? (
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={monitoring.telemetry_series}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="id" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Line type="monotone" dataKey="latency_ms" stroke="#10b981" name="Latency (ms)" />
                      <Line type="monotone" dataKey="drift_score" stroke="#f59e0b" name="Drift Score" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="h-60 flex items-center justify-center text-sm text-slate-500">
                  No prediction requests recorded yet.
                </div>
              )}
            </div>

            <div className="card overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
                <h2 className="font-semibold text-white">Per-Feature Drift Breakdown</h2>
                <StatusBadge status={monitoring.drift_report.severity} />
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="px-3 py-2">Feature</th>
                      <th className="px-3 py-2">PSI</th>
                      <th className="px-3 py-2">Mean Shift (Z)</th>
                      <th className="px-3 py-2">Baseline → Current</th>
                      <th className="px-3 py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {(monitoring.drift_report.feature_drift || []).map((f) => (
                      <tr key={f.feature}>
                        <td className="px-3 py-2 font-medium text-white">{f.feature}</td>
                        <td className="px-3 py-2 font-mono">{f.psi}</td>
                        <td className="px-3 py-2 font-mono">{f.mean_shift_z ?? '—'}</td>
                        <td className="px-3 py-2 font-mono text-slate-300">
                          {f.baseline_mean !== undefined
                            ? `${f.baseline_mean} → ${f.current_mean}`
                            : `${f.unseen_category_pct ?? 0}% unseen`}
                        </td>
                        <td className="px-3 py-2">
                          <StatusBadge status={f.status} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="card overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 font-semibold text-white">
              Recent Prediction Logs
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-3 py-2">Log ID</th>
                    <th className="px-3 py-2">Status</th>
                    <th className="px-3 py-2">Prediction</th>
                    <th className="px-3 py-2">Latency</th>
                    <th className="px-3 py-2">Drift</th>
                    <th className="px-3 py-2">Input Snapshot</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {logs.map((l) => (
                    <tr key={l.id}>
                      <td className="px-3 py-2 font-mono">#{l.id}</td>
                      <td className="px-3 py-2">
                        <StatusBadge status={l.status} />
                      </td>
                      <td className="px-3 py-2 font-mono text-emerald-300">
                        {JSON.stringify(l.prediction_output)}
                      </td>
                      <td className="px-3 py-2 font-mono">{l.latency_ms} ms</td>
                      <td className="px-3 py-2 font-mono text-amber-300">{l.drift_score}</td>
                      <td className="px-3 py-2 font-mono text-slate-400 max-w-md truncate">
                        {JSON.stringify(l.input_features)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
