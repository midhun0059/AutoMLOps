import React, { useEffect, useState } from 'react';
import {
  CheckSquare,
  Eye,
  FlaskConical,
  GitCompare,
  Layers,
  RotateCcw,
  Square,
  Trash2,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { experimentsApi, extractError, projectsApi, registryApi } from '../api/client';
import DataTable from '../components/DataTable';
import Modal from '../components/Modal';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

const CHART_COLORS = ['#6366f1', '#10b981', '#f59e0b', '#06b6d4', '#ec4899'];

export default function ExperimentsPage() {
  const { addToast } = useToast();
  const [projects, setProjects] = useState([]);
  const [projectId, setProjectId] = useState('');
  const [taskType, setTaskType] = useState('');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [data, setData] = useState({ items: [], total: 0 });
  const [loading, setLoading] = useState(true);

  const [selectedIds, setSelectedIds] = useState([]);
  const [compareResult, setCompareResult] = useState(null);
  const [detailExp, setDetailExp] = useState(null);

  const [regModalExp, setRegModalExp] = useState(null);
  const [regForm, setRegForm] = useState({ name: '', description: '', stage: 'Staging', notes: '' });

  useEffect(() => {
    projectsApi.list({ page_size: 100 }).then((r) => setProjects(r.items || []));
  }, []);

  const load = async () => {
    setLoading(true);
    try {
      const res = await experimentsApi.list({
        project_id: projectId ? Number(projectId) : undefined,
        task_type: taskType || undefined,
        search: search || undefined,
        page,
        page_size: 15,
      });
      setData(res);
    } catch (err) {
      addToast(extractError(err, 'Failed to load experiments'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [projectId, taskType, search, page]);

  const toggleSelect = (id) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleCompare = async () => {
    if (selectedIds.length < 2) {
      addToast('Select at least 2 experiments to compare', 'info');
      return;
    }
    try {
      const res = await experimentsApi.compare(selectedIds);
      setCompareResult(res);
    } catch (err) {
      addToast(extractError(err, 'Comparison failed'), 'error');
    }
  };

  const handleRerun = async (exp) => {
    try {
      const res = await experimentsApi.rerun(exp.id);
      addToast(`Re-ran experiment #${exp.id} as #${res.id}`, 'success');
      load();
    } catch (err) {
      addToast(extractError(err, 'Re-run failed'), 'error');
    }
  };

  const handleDelete = async (exp) => {
    if (!window.confirm(`Delete experiment #${exp.id} (${exp.name})?`)) return;
    try {
      await experimentsApi.remove(exp.id);
      addToast('Experiment deleted', 'success');
      setSelectedIds((prev) => prev.filter((x) => x !== exp.id));
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const openRegisterModal = (exp) => {
    setRegModalExp(exp);
    setRegForm({
      name: `${exp.task_type}-${exp.algorithm_key}`.replace(/_/g, '-'),
      description: `Model trained with ${exp.algorithm_name}`,
      stage: 'Staging',
      notes: `From Experiment #${exp.id}`,
    });
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    try {
      const res = await registryApi.registerModel({
        project_id: regModalExp.project_id,
        experiment_id: regModalExp.id,
        ...regForm,
      });
      addToast(
        `Registered ${res.model.name} v${res.version.version_number} (${res.version.stage})`,
        'success'
      );
      setRegModalExp(null);
    } catch (err) {
      addToast(extractError(err, 'Failed to register model'), 'error');
    }
  };

  const columns = [
    {
      key: 'select',
      label: '',
      render: (r) => (
        <button onClick={() => toggleSelect(r.id)} className="text-slate-400 hover:text-indigo-400">
          {selectedIds.includes(r.id) ? (
            <CheckSquare className="w-4 h-4 text-indigo-400" />
          ) : (
            <Square className="w-4 h-4" />
          )}
        </button>
      ),
    },
    {
      key: 'name',
      label: 'Experiment',
      render: (r) => (
        <div>
          <p className="font-semibold text-white">
            #{r.id} · {r.name}
          </p>
          <p className="text-xs text-slate-400">
            {r.algorithm_name} ({r.engine_used}) · seed {r.random_seed}
          </p>
        </div>
      ),
    },
    { key: 'task_type', label: 'Task', render: (r) => <span className="text-xs">{r.task_type}</span> },
    { key: 'status', label: 'Status', render: (r) => <StatusBadge status={r.status} /> },
    {
      key: 'primary',
      label: 'Primary Metric',
      render: (r) =>
        r.primary_metric_value !== null ? (
          <span className="font-mono text-xs text-indigo-300">
            {r.primary_metric_name}: {r.primary_metric_value}
          </span>
        ) : (
          '—'
        ),
    },
    {
      key: 'duration',
      label: 'Duration',
      render: (r) => <span className="text-xs text-slate-400">{r.duration_ms} ms</span>,
    },
    {
      key: 'actions',
      label: 'Actions',
      render: (r) => (
        <div className="flex items-center gap-1.5">
          <button onClick={() => setDetailExp(r)} className="btn-secondary text-xs py-1 px-2">
            <Eye className="w-3.5 h-3.5" /> Evaluate
          </button>
          {r.status === 'completed' && (
            <button
              onClick={() => openRegisterModal(r)}
              className="btn-primary text-xs py-1 px-2"
              title="Register Model"
            >
              <Layers className="w-3.5 h-3.5" /> Register
            </button>
          )}
          <button
            onClick={() => handleRerun(r)}
            className="btn-secondary text-xs py-1 px-2"
            title="Reproduce Run"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button onClick={() => handleDelete(r)} className="btn-danger text-xs py-1 px-2">
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      ),
    },
  ];

  const evalDetails = detailExp?.evaluation_details || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <FlaskConical className="w-6 h-6 text-indigo-400" />
            Experiments, Evaluation & Comparison
          </h1>
          <p className="text-sm text-slate-400">
            Track reproducible runs, inspect task-specific evaluations, compare models, and register winners
          </p>
        </div>
        <button
          onClick={handleCompare}
          disabled={selectedIds.length < 2}
          className="btn-primary"
        >
          <GitCompare className="w-4 h-4" />
          Compare Selected ({selectedIds.length})
        </button>
      </div>

      <div className="flex flex-wrap gap-3">
        <select
          className="input w-48"
          value={projectId}
          onChange={(e) => {
            setProjectId(e.target.value);
            setPage(1);
          }}
        >
          <option value="">All Projects</option>
          {projects.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
        <select
          className="input w-52"
          value={taskType}
          onChange={(e) => {
            setTaskType(e.target.value);
            setPage(1);
          }}
        >
          <option value="">All Task Types</option>
          <option value="classification">Classification</option>
          <option value="regression">Regression</option>
          <option value="clustering">Clustering</option>
          <option value="dimensionality_reduction">Dimensionality Reduction</option>
          <option value="feature_selection">Feature Selection</option>
        </select>
      </div>

      <DataTable
        columns={columns}
        rows={data.items}
        total={data.total}
        page={page}
        pageSize={15}
        onPageChange={setPage}
        search={search}
        onSearchChange={(v) => {
          setSearch(v);
          setPage(1);
        }}
        searchPlaceholder="Search experiments..."
        loading={loading}
      />

      {/* Side-by-side Model Comparison Panel */}
      {compareResult && (
        <div className="card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-semibold text-white">Model Comparison ({compareResult.count} models)</h2>
              <p className="text-xs text-slate-400">
                Best performer: Experiment #{compareResult.best_experiment_id ?? 'N/A'}
              </p>
            </div>
            <button onClick={() => setCompareResult(null)} className="btn-secondary text-xs">
              Close Comparison
            </button>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={compareResult.chart_data}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                />
                <Legend />
                {compareResult.metric_keys.slice(0, 4).map((mk, i) => (
                  <Bar key={mk} dataKey={mk} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-3 py-2">Experiment</th>
                  <th className="px-3 py-2">Duration</th>
                  {compareResult.metric_keys.map((mk) => (
                    <th key={mk} className="px-3 py-2">
                      {mk}
                    </th>
                  ))}
                  <th className="px-3 py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {compareResult.experiments.map((e) => (
                  <tr
                    key={e.id}
                    className={e.id === compareResult.best_experiment_id ? 'bg-emerald-950/20' : ''}
                  >
                    <td className="px-3 py-2 font-medium text-white">
                      #{e.id} {e.algorithm_name}{' '}
                      {e.id === compareResult.best_experiment_id && (
                        <span className="ml-1 px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px]">
                          BEST
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-slate-400">{e.duration_ms} ms</td>
                    {compareResult.metric_keys.map((mk) => (
                      <td key={mk} className="px-3 py-2 font-mono text-slate-200">
                        {e.metrics?.[mk] ?? '—'}
                      </td>
                    ))}
                    <td className="px-3 py-2">
                      {e.status === 'completed' && (
                        <button
                          onClick={() => openRegisterModal(e)}
                          className="btn-primary text-xs py-1 px-2"
                        >
                          Register
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Evaluation Detail Modal */}
      <Modal
        open={Boolean(detailExp)}
        onClose={() => setDetailExp(null)}
        title={detailExp ? `Evaluation: #${detailExp.id} ${detailExp.name}` : ''}
        maxWidth="max-w-4xl"
      >
        {detailExp && (
          <div className="space-y-5 text-sm">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {Object.entries(detailExp.metrics || {}).map(([k, v]) => (
                <div key={k} className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <p className="text-[11px] uppercase text-slate-400">{k}</p>
                  <p className="text-lg font-bold text-indigo-300 font-mono">{v}</p>
                </div>
              ))}
            </div>

            {detailExp.error_message && (
              <div className="p-3 rounded-lg bg-rose-500/15 border border-rose-500/30 text-rose-200 text-xs">
                {detailExp.error_message}
              </div>
            )}

            {/* Confusion Matrix */}
            {evalDetails.confusion_matrix && (
              <div>
                <h3 className="font-semibold text-white mb-2">Confusion Matrix</h3>
                <div className="overflow-x-auto">
                  <table className="text-xs border-collapse">
                    <thead>
                      <tr>
                        <th className="p-2 text-slate-400">Actual \ Pred</th>
                        {evalDetails.confusion_matrix.labels.map((lbl) => (
                          <th key={lbl} className="p-2 text-slate-300 border border-slate-800">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {evalDetails.confusion_matrix.matrix.map((row, ri) => (
                        <tr key={ri}>
                          <td className="p-2 font-medium text-slate-300 border border-slate-800">
                            {evalDetails.confusion_matrix.labels[ri]}
                          </td>
                          {row.map((val, ci) => (
                            <td
                              key={ci}
                              className={`p-2 text-center font-mono border border-slate-800 ${
                                ri === ci ? 'bg-emerald-500/20 text-emerald-200' : 'bg-slate-950 text-slate-300'
                              }`}
                            >
                              {val}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* Feature Importances */}
            {evalDetails.feature_importances?.length > 0 && (
              <div>
                <h3 className="font-semibold text-white mb-2">Feature Importances</h3>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={evalDetails.feature_importances}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="feature" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Bar dataKey="importance" fill="#10b981" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Regression Actual vs Predicted */}
            {evalDetails.actual_vs_predicted?.length > 0 && (
              <div>
                <h3 className="font-semibold text-white mb-2">Actual vs Predicted</h3>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="actual" name="Actual" stroke="#94a3b8" />
                      <YAxis dataKey="predicted" name="Predicted" stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Scatter data={evalDetails.actual_vs_predicted} fill="#6366f1" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Clustering Cluster Sizes */}
            {evalDetails.cluster_sizes?.length > 0 && (
              <div>
                <h3 className="font-semibold text-white mb-2">Cluster Size Distribution</h3>
                <div className="h-48">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={evalDetails.cluster_sizes}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="cluster" stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Bar dataKey="count" fill="#06b6d4" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Dim Reduction Variance */}
            {evalDetails.variance_by_component?.length > 0 && (
              <div>
                <h3 className="font-semibold text-white mb-2">Explained Variance Ratio</h3>
                <div className="h-48">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={evalDetails.variance_by_component}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="component" stroke="#94a3b8" />
                      <YAxis stroke="#94a3b8" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Bar dataKey="variance_ratio" fill="#6366f1" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* SelectKBest Scores */}
            {evalDetails.feature_scores?.length > 0 && (
              <div>
                <h3 className="font-semibold text-white mb-2">SelectKBest Feature Ranking</h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-1.5">Feature</th>
                        <th className="py-1.5">Score</th>
                        <th className="py-1.5">p-value</th>
                        <th className="py-1.5">Selected</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800">
                      {evalDetails.feature_scores.map((f) => (
                        <tr key={f.feature}>
                          <td className="py-1.5 text-white">{f.feature}</td>
                          <td className="py-1.5 font-mono text-indigo-300">{f.score}</td>
                          <td className="py-1.5 font-mono text-slate-400">{f.p_value}</td>
                          <td className="py-1.5">{f.selected ? 'Yes' : 'No'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-400">
              <strong>Hyperparameters:</strong> {JSON.stringify(detailExp.hyperparameters)} ·{' '}
              <strong>Artifact:</strong> {detailExp.artifact_path}
            </div>
          </div>
        )}
      </Modal>

      {/* Register Model Modal */}
      <Modal
        open={Boolean(regModalExp)}
        onClose={() => setRegModalExp(null)}
        title="Register Model to Registry"
      >
        <form onSubmit={handleRegister} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Registered Model Name</label>
            <input
              className="input"
              required
              value={regForm.name}
              onChange={(e) => setRegForm({ ...regForm, name: e.target.value })}
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Initial Stage</label>
            <select
              className="input"
              value={regForm.stage}
              onChange={(e) => setRegForm({ ...regForm, stage: e.target.value })}
            >
              <option value="None">None</option>
              <option value="Staging">Staging</option>
              <option value="Production">Production</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Version Notes</label>
            <input
              className="input"
              value={regForm.notes}
              onChange={(e) => setRegForm({ ...regForm, notes: e.target.value })}
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={() => setRegModalExp(null)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Register Version
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
