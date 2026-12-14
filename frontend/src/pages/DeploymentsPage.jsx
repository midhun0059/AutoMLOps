import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, Pause, Play, Plus, Rocket, Send, Square, Trash2 } from 'lucide-react';
import { deploymentsApi, extractError, registryApi } from '../api/client';
import Modal from '../components/Modal';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

export default function DeploymentsPage() {
  const { addToast } = useToast();
  const [deployments, setDeployments] = useState([]);
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);

  const [createOpen, setCreateOpen] = useState(false);
  const [createForm, setCreateForm] = useState({
    registered_model_id: '',
    model_version_id: '',
    name: '',
    environment: 'production',
    latency_sla_ms: 250,
    drift_threshold: 0.25,
  });

  const [activeDep, setActiveDep] = useState(null);
  const [featureInputs, setFeatureInputs] = useState({});
  const [rawJson, setRawJson] = useState('{}');
  const [predResult, setPredResult] = useState(null);
  const [predicting, setPredicting] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const [depRes, modRes] = await Promise.all([
        deploymentsApi.list({ page_size: 50 }),
        registryApi.listModels({ page_size: 50 }),
      ]);
      const items = depRes.items || [];
      setDeployments(items);
      const mItems = modRes.items || [];
      setModels(mItems);
      if (mItems.length > 0 && !createForm.registered_model_id) {
        const firstM = mItems[0];
        const firstV = firstM.versions?.[0];
        setCreateForm((f) => ({
          ...f,
          registered_model_id: String(firstM.id),
          model_version_id: firstV ? String(firstV.id) : '',
          name: `${firstM.name}-endpoint`,
        }));
      }
      if (activeDep) {
        const updated = items.find((d) => d.id === activeDep.id);
        if (updated) setActiveDep(updated);
      }
    } catch (err) {
      addToast(extractError(err, 'Failed to load deployments'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const selectDeploymentForPredict = (dep) => {
    setActiveDep(dep);
    setPredResult(null);
    const defaults = {};
    (dep.feature_schema || []).forEach((f) => {
      if (f.kind === 'numeric') {
        defaults[f.name] = f.example !== undefined && f.example !== null ? Number(f.example) : 0;
      } else {
        defaults[f.name] = f.categories?.[0] || f.example || '';
      }
    });
    setFeatureInputs(defaults);
    setRawJson(JSON.stringify(defaults, null, 2));
  };

  const handleLifecycle = async (dep, status) => {
    try {
      await deploymentsApi.update(dep.id, { status });
      addToast(`Deployment "${dep.name}" is now ${status}`, 'success');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const handleDelete = async (dep) => {
    if (!window.confirm(`Delete deployment "${dep.name}"?`)) return;
    try {
      await deploymentsApi.remove(dep.id);
      addToast('Deployment deleted', 'success');
      if (activeDep?.id === dep.id) setActiveDep(null);
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const handleCreate = async (e) => {
    e.preventDefault();
    const m = models.find((x) => String(x.id) === String(createForm.registered_model_id));
    if (!m) return;
    try {
      await deploymentsApi.create({
        project_id: m.project_id,
        registered_model_id: m.id,
        model_version_id: Number(createForm.model_version_id),
        name: createForm.name,
        environment: createForm.environment,
        latency_sla_ms: Number(createForm.latency_sla_ms),
        drift_threshold: Number(createForm.drift_threshold),
      });
      addToast('Deployment created', 'success');
      setCreateOpen(false);
      load();
    } catch (err) {
      addToast(extractError(err, 'Failed to create deployment'), 'error');
    }
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    if (!activeDep) return;
    setPredicting(true);
    try {
      let payloadFeatures = featureInputs;
      try {
        payloadFeatures = JSON.parse(rawJson);
      } catch {
        // fallback to form inputs if JSON wasn't edited
      }
      const res = await deploymentsApi.predict(activeDep.id, payloadFeatures);
      setPredResult(res);
      addToast(`Prediction completed in ${res.latency_ms} ms`, 'success');
      load();
    } catch (err) {
      addToast(extractError(err, 'Prediction failed'), 'error');
    } finally {
      setPredicting(false);
    }
  };

  const updateFormField = (key, value, kind) => {
    const parsed = kind === 'numeric' ? (value === '' ? '' : Number(value)) : value;
    const next = { ...featureInputs, [key]: parsed };
    setFeatureInputs(next);
    setRawJson(JSON.stringify(next, null, 2));
  };

  const selectedModel = models.find(
    (m) => String(m.id) === String(createForm.registered_model_id)
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <Rocket className="w-6 h-6 text-indigo-400" />
            Deployments & Authenticated Serving
          </h1>
          <p className="text-sm text-slate-400">
            Manage live model endpoints, swap versions, control lifecycle states, and run real-time predictions
          </p>
        </div>
        <button
          onClick={() => setCreateOpen(true)}
          disabled={models.length === 0}
          className="btn-primary"
        >
          <Plus className="w-4 h-4" /> New Deployment
        </button>
      </div>

      {loading && deployments.length === 0 ? (
        <div className="text-slate-400 py-10 text-center">Loading deployments...</div>
      ) : deployments.length === 0 ? (
        <div className="card p-8 text-center text-sm text-slate-400">
          No deployments yet. Deploy a registered model version from the Model Registry or click New Deployment.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {deployments.map((d) => (
            <div key={d.id} className="card p-5 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="font-bold text-white">{d.name}</h2>
                    <StatusBadge status={d.status} />
                    <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                      {d.environment}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    {d.registered_model_name} v{d.version_number} · {d.task_type} ·{' '}
                    <code className="text-indigo-300">/api/deployments/{d.id}/predict</code>
                  </p>
                </div>
                <button onClick={() => handleDelete(d)} className="btn-danger text-xs p-1.5">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                  <span className="text-slate-400 block">Requests</span>
                  <span className="font-mono font-bold text-white">{d.request_count}</span>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                  <span className="text-slate-400 block">Avg Latency</span>
                  <span className="font-mono font-bold text-emerald-300">{d.avg_latency_ms} ms</span>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                  <span className="text-slate-400 block">Error Rate</span>
                  <span className="font-mono font-bold text-slate-200">
                    {(d.error_rate * 100).toFixed(1)}%
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  onClick={() => selectDeploymentForPredict(d)}
                  disabled={d.status !== 'active'}
                  className="btn-primary text-xs py-1.5 px-3"
                >
                  <Send className="w-3.5 h-3.5" /> Test Predict
                </button>
                <Link to={`/monitoring?deployment=${d.id}`} className="btn-secondary text-xs py-1.5 px-3">
                  <Activity className="w-3.5 h-3.5" /> Monitor & Drift
                </Link>
                {d.status !== 'active' && (
                  <button
                    onClick={() => handleLifecycle(d, 'active')}
                    className="btn-secondary text-xs py-1.5 px-2.5"
                  >
                    <Play className="w-3.5 h-3.5" /> Activate
                  </button>
                )}
                {d.status === 'active' && (
                  <button
                    onClick={() => handleLifecycle(d, 'paused')}
                    className="btn-secondary text-xs py-1.5 px-2.5"
                  >
                    <Pause className="w-3.5 h-3.5" /> Pause
                  </button>
                )}
                {d.status !== 'stopped' && (
                  <button
                    onClick={() => handleLifecycle(d, 'stopped')}
                    className="btn-secondary text-xs py-1.5 px-2.5"
                  >
                    <Square className="w-3.5 h-3.5" /> Stop
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Live Prediction Tester */}
      {activeDep && (
        <div className="card p-5 space-y-4 border-indigo-500/40">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-semibold text-white">
                Live Inference Tester: {activeDep.name} (v{activeDep.version_number})
              </h2>
              <p className="text-xs text-slate-400">
                Authenticated POST /api/deployments/{activeDep.id}/predict
              </p>
            </div>
            <button onClick={() => setActiveDep(null)} className="btn-secondary text-xs">
              Close
            </button>
          </div>

          <form onSubmit={handlePredict} className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="space-y-3">
              <p className="text-xs font-medium text-slate-300">Feature Form</p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {(activeDep.feature_schema || []).map((f) => (
                  <div key={f.name}>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      {f.name} ({f.kind})
                    </label>
                    {f.categories?.length > 0 ? (
                      <select
                        className="input py-1.5 text-xs"
                        value={featureInputs[f.name] ?? ''}
                        onChange={(e) => updateFormField(f.name, e.target.value, f.kind)}
                      >
                        {f.categories.map((cat) => (
                          <option key={cat} value={cat}>
                            {cat}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type={f.kind === 'numeric' ? 'number' : 'text'}
                        step="any"
                        className="input py-1.5 text-xs"
                        value={featureInputs[f.name] ?? ''}
                        onChange={(e) => updateFormField(f.name, e.target.value, f.kind)}
                      />
                    )}
                  </div>
                ))}
              </div>
            </div>

            <div className="space-y-3">
              <p className="text-xs font-medium text-slate-300">Raw JSON Payload (editable for drift testing)</p>
              <textarea
                rows={6}
                className="input font-mono text-xs"
                value={rawJson}
                onChange={(e) => setRawJson(e.target.value)}
              />
              <button type="submit" disabled={predicting} className="btn-primary w-full">
                <Send className="w-4 h-4" />
                {predicting ? 'Running Inference...' : 'Run Authenticated Prediction'}
              </button>
            </div>
          </form>

          {predResult && (
            <div className="p-4 rounded-xl bg-slate-950 border border-emerald-500/30 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-xs text-slate-400">Prediction Output:</span>
                  <p className="text-xl font-bold text-emerald-300 font-mono">
                    {JSON.stringify(predResult.prediction)}
                  </p>
                </div>
                <div className="text-right text-xs text-slate-300 font-mono">
                  <p>Latency: {predResult.latency_ms} ms</p>
                  <p>Sample Drift Score: {predResult.drift_score}</p>
                </div>
              </div>
              {predResult.probabilities && (
                <div className="pt-2 border-t border-slate-800 space-y-1">
                  <p className="text-xs text-slate-400">Class Probabilities</p>
                  {Object.entries(predResult.probabilities).map(([cls, prob]) => (
                    <div key={cls} className="flex items-center gap-2 text-xs">
                      <span className="w-28 text-slate-300 truncate">{cls}</span>
                      <div className="flex-1 h-2 rounded bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-indigo-500"
                          style={{ width: `${Math.round(prob * 100)}%` }}
                        />
                      </div>
                      <span className="w-12 text-right font-mono text-slate-300">
                        {(prob * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <Modal open={createOpen} onClose={() => setCreateOpen(false)} title="Create Deployment">
        <form onSubmit={handleCreate} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Registered Model</label>
            <select
              className="input"
              value={createForm.registered_model_id}
              onChange={(e) => {
                const m = models.find((x) => String(x.id) === e.target.value);
                setCreateForm({
                  ...createForm,
                  registered_model_id: e.target.value,
                  model_version_id: m?.versions?.[0] ? String(m.versions[0].id) : '',
                });
              }}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.task_type})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Model Version</label>
            <select
              className="input"
              value={createForm.model_version_id}
              onChange={(e) => setCreateForm({ ...createForm, model_version_id: e.target.value })}
            >
              {(selectedModel?.versions || []).map((v) => (
                <option key={v.id} value={v.id}>
                  v{v.version_number} ({v.stage}) — {v.primary_metric_name}: {v.primary_metric_value}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Deployment Name</label>
            <input
              className="input"
              required
              value={createForm.name}
              onChange={(e) => setCreateForm({ ...createForm, name: e.target.value })}
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Environment</label>
              <select
                className="input"
                value={createForm.environment}
                onChange={(e) => setCreateForm({ ...createForm, environment: e.target.value })}
              >
                <option value="production">production</option>
                <option value="staging">staging</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Latency SLA (ms)</label>
              <input
                type="number"
                className="input"
                value={createForm.latency_sla_ms}
                onChange={(e) => setCreateForm({ ...createForm, latency_sla_ms: e.target.value })}
              />
            </div>
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={() => setCreateOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Deploy Model
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
