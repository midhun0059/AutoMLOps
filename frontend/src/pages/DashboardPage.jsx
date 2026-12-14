import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  Cpu,
  Database,
  FlaskConical,
  FolderKanban,
  Layers,
  RefreshCw,
  Rocket,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { dashboardApi, extractError } from '../api/client';
import MetricCard from '../components/MetricCard';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

const PIE_COLORS = ['#6366f1', '#10b981', '#f59e0b', '#06b6d4', '#ec4899'];

export default function DashboardPage() {
  const [summary, setSummary] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const { addToast } = useToast();

  const load = async () => {
    setLoading(true);
    try {
      const [s, h] = await Promise.all([dashboardApi.summary(), dashboardApi.health()]);
      setSummary(s);
      setHealth(h);
    } catch (err) {
      addToast(extractError(err, 'Failed to load dashboard'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) {
    return <div className="text-slate-400 py-12 text-center">Loading dashboard telemetry...</div>;
  }

  const kpis = summary?.kpis || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">ML Lifecycle Dashboard</h1>
          <p className="text-sm text-slate-400">
            Real-time overview of your projects, experiments, model versions, deployments, and drift
          </p>
        </div>
        <div className="flex items-center gap-2">
          {health && (
            <span className="text-xs px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-300">
              Engine: {health.native_sklearn_available ? 'scikit-learn' : 'Portable NumPy/SciPy'}
              {health.native_xgboost_available ? ' + XGBoost' : ''}
            </span>
          )}
          <button onClick={load} className="btn-secondary">
            <RefreshCw className="w-4 h-4" />
            Refresh
          </button>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Projects & Datasets"
          value={kpis.total_projects ?? 0}
          subtitle={`${kpis.total_datasets ?? 0} datasets uploaded`}
          icon={FolderKanban}
          accent="indigo"
        />
        <MetricCard
          title="Experiments"
          value={kpis.total_experiments ?? 0}
          subtitle={`${kpis.completed_experiments ?? 0} completed runs`}
          icon={FlaskConical}
          accent="cyan"
        />
        <MetricCard
          title="Registered Models"
          value={kpis.total_models ?? 0}
          subtitle={`${kpis.total_versions ?? 0} immutable versions`}
          icon={Layers}
          accent="emerald"
        />
        <MetricCard
          title="Active Deployments"
          value={kpis.active_deployments ?? 0}
          subtitle={`${kpis.total_predictions ?? 0} predictions · ${kpis.pending_retraining ?? 0} retrain pending`}
          icon={Rocket}
          accent={kpis.pending_retraining > 0 ? 'amber' : 'indigo'}
        />
      </div>

      {/* Quick Actions */}
      <div className="card p-4 flex flex-wrap items-center justify-between gap-3">
        <span className="text-sm font-medium text-slate-300">Quick Workflow Actions</span>
        <div className="flex flex-wrap gap-2">
          <Link to="/projects" className="btn-secondary text-xs">
            <FolderKanban className="w-3.5 h-3.5" /> New Project
          </Link>
          <Link to="/datasets" className="btn-secondary text-xs">
            <Database className="w-3.5 h-3.5" /> Upload Dataset
          </Link>
          <Link to="/training" className="btn-primary text-xs">
            <Cpu className="w-3.5 h-3.5" /> Train Models
          </Link>
          <Link to="/deployments" className="btn-secondary text-xs">
            <Rocket className="w-3.5 h-3.5" /> Predict & Serve
          </Link>
          <Link to="/monitoring" className="btn-secondary text-xs">
            <Activity className="w-3.5 h-3.5" /> Inspect Drift
          </Link>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="card p-4 lg:col-span-2">
          <h2 className="font-semibold text-white mb-1">Algorithm Performance Overview</h2>
          <p className="text-xs text-slate-400 mb-4">
            Average primary evaluation score across completed experiments
          </p>
          {summary?.algorithm_performance?.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.algorithm_performance}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="algorithm" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                  />
                  <Bar dataKey="avg_score" fill="#6366f1" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center text-sm text-slate-500">
              Train models in ML Training Studio to populate performance charts.
            </div>
          )}
        </div>

        <div className="card p-4">
          <h2 className="font-semibold text-white mb-1">Experiments by Task Type</h2>
          <p className="text-xs text-slate-400 mb-4">Distribution across ML problem types</p>
          {summary?.experiments_by_task?.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={summary.experiments_by_task}
                    dataKey="count"
                    nameKey="task_type"
                    cx="50%"
                    cy="50%"
                    outerRadius={80}
                    label={({ task_type, count }) => `${task_type} (${count})`}
                  >
                    {summary.experiments_by_task.map((_, idx) => (
                      <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center text-sm text-slate-500">
              No experiments recorded yet.
            </div>
          )}
        </div>
      </div>

      {/* Telemetry & Recent Experiments */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="card p-4">
          <h2 className="font-semibold text-white mb-1">Live Prediction Latency & Drift Trend</h2>
          <p className="text-xs text-slate-400 mb-4">Recent inference calls across active deployments</p>
          {summary?.prediction_telemetry?.length > 0 ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={summary.prediction_telemetry}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="id" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                  />
                  <Line type="monotone" dataKey="latency_ms" stroke="#10b981" name="Latency (ms)" dot={false} />
                  <Line type="monotone" dataKey="drift_score" stroke="#f59e0b" name="Drift Score" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-56 flex items-center justify-center text-sm text-slate-500">
              No live predictions served yet.
            </div>
          )}
        </div>

        <div className="card p-4">
          <div className="flex items-center justify-between mb-3">
            <h2 className="font-semibold text-white">Recent Experiments</h2>
            <Link to="/experiments" className="text-xs text-indigo-400 hover:text-indigo-300">
              View all →
            </Link>
          </div>
          {summary?.recent_experiments?.length > 0 ? (
            <div className="space-y-2">
              {summary.recent_experiments.map((e) => (
                <div
                  key={e.id}
                  className="flex items-center justify-between p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/80 text-xs"
                >
                  <div className="min-w-0 pr-2">
                    <p className="font-medium text-slate-200 truncate">{e.name}</p>
                    <p className="text-slate-400">
                      {e.algorithm_name} · {e.task_type}
                    </p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {e.primary_metric_value !== null && (
                      <span className="font-mono text-indigo-300">
                        {e.primary_metric_name}: {e.primary_metric_value}
                      </span>
                    )}
                    <StatusBadge status={e.status} />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="py-12 text-center text-sm text-slate-500">
              No experiments run yet.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
