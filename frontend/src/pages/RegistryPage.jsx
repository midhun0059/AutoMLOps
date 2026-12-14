import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Layers, Rocket, Trash2 } from 'lucide-react';
import { deploymentsApi, extractError, projectsApi, registryApi } from '../api/client';
import Modal from '../components/Modal';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

export default function RegistryPage() {
  const [projects, setProjects] = useState([]);
  const [projectId, setProjectId] = useState('');
  const [search, setSearch] = useState('');
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [deployTarget, setDeployTarget] = useState(null);
  const [deployForm, setDeployForm] = useState({
    name: '',
    environment: 'production',
    latency_sla_ms: 250,
    drift_threshold: 0.25,
  });
  const navigate = useNavigate();
  const { addToast } = useToast();

  useEffect(() => {
    projectsApi.list({ page_size: 100 }).then((r) => setProjects(r.items || []));
  }, []);

  const load = async () => {
    setLoading(true);
    try {
      const res = await registryApi.listModels({
        project_id: projectId ? Number(projectId) : undefined,
        search: search || undefined,
        page_size: 50,
      });
      setModels(res.items || []);
    } catch (err) {
      addToast(extractError(err, 'Failed to load model registry'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [projectId, search]);

  const handleStageChange = async (versionId, stage) => {
    try {
      await registryApi.transitionStage(versionId, { stage });
      addToast(`Version transitioned to ${stage}`, 'success');
      load();
    } catch (err) {
      addToast(extractError(err, 'Stage transition failed'), 'error');
    }
  };

  const handleDeleteModel = async (model) => {
    if (!window.confirm(`Delete registered model "${model.name}" and all versions?`)) return;
    try {
      await registryApi.deleteModel(model.id);
      addToast('Registered model deleted', 'success');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const openDeploy = (model, version) => {
    setDeployTarget({ model, version });
    setDeployForm({
      name: `${model.name}-v${version.version_number}`,
      environment: version.stage === 'Production' ? 'production' : 'staging',
      latency_sla_ms: 250,
      drift_threshold: 0.25,
    });
  };

  const handleDeploy = async (e) => {
    e.preventDefault();
    try {
      await deploymentsApi.create({
        project_id: deployTarget.model.project_id,
        registered_model_id: deployTarget.model.id,
        model_version_id: deployTarget.version.id,
        ...deployForm,
        latency_sla_ms: Number(deployForm.latency_sla_ms),
        drift_threshold: Number(deployForm.drift_threshold),
      });
      addToast('Deployment created and activated', 'success');
      setDeployTarget(null);
      navigate('/deployments');
    } catch (err) {
      addToast(extractError(err, 'Failed to deploy version'), 'error');
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <Layers className="w-6 h-6 text-indigo-400" />
          Model Registry & Versioning
        </h1>
        <p className="text-sm text-slate-400">
          Manage immutable model versions, lifecycle stages (Staging / Production / Archived), and one-click deployment
        </p>
      </div>

      <div className="flex flex-wrap gap-3">
        <select
          className="input w-48"
          value={projectId}
          onChange={(e) => setProjectId(e.target.value)}
        >
          <option value="">All Projects</option>
          {projects.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
        <input
          className="input w-64"
          placeholder="Search registered models..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>

      {loading ? (
        <div className="text-slate-400 py-10 text-center">Loading registered models...</div>
      ) : models.length === 0 ? (
        <div className="card p-8 text-center text-sm text-slate-400">
          No models registered yet. Register a completed experiment from the Experiments page.
        </div>
      ) : (
        <div className="space-y-4">
          {models.map((m) => (
            <div key={m.id} className="card p-5 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2.5">
                    <h2 className="text-lg font-bold text-white">{m.name}</h2>
                    <span className="px-2 py-0.5 rounded bg-slate-800 text-xs text-slate-300">
                      {m.task_type}
                    </span>
                    {m.production_version && (
                      <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-xs font-medium">
                        Prod: v{m.production_version}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-400 mt-1">{m.description || 'No description'}</p>
                </div>
                <button onClick={() => handleDeleteModel(m)} className="btn-danger text-xs">
                  <Trash2 className="w-3.5 h-3.5" /> Delete Model
                </button>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950/70 text-slate-400 uppercase border-b border-slate-800">
                    <tr>
                      <th className="px-3 py-2">Version</th>
                      <th className="px-3 py-2">Stage</th>
                      <th className="px-3 py-2">Primary Metric</th>
                      <th className="px-3 py-2">Checksum (SHA-256)</th>
                      <th className="px-3 py-2">Notes</th>
                      <th className="px-3 py-2">Stage Transition</th>
                      <th className="px-3 py-2">Deploy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {m.versions.map((v) => (
                      <tr key={v.id}>
                        <td className="px-3 py-2.5 font-mono font-bold text-white">v{v.version_number}</td>
                        <td className="px-3 py-2.5">
                          <StatusBadge status={v.stage} />
                        </td>
                        <td className="px-3 py-2.5 font-mono text-indigo-300">
                          {v.primary_metric_name}: {v.primary_metric_value ?? '—'}
                        </td>
                        <td className="px-3 py-2.5 font-mono text-slate-400">
                          {v.artifact_checksum ? `${v.artifact_checksum.slice(0, 12)}…` : '—'}
                        </td>
                        <td className="px-3 py-2.5 text-slate-300 max-w-xs truncate">{v.notes}</td>
                        <td className="px-3 py-2.5">
                          <select
                            className="input py-1 text-xs w-32"
                            value={v.stage}
                            onChange={(e) => handleStageChange(v.id, e.target.value)}
                          >
                            <option value="None">None</option>
                            <option value="Staging">Staging</option>
                            <option value="Production">Production</option>
                            <option value="Archived">Archived</option>
                          </select>
                        </td>
                        <td className="px-3 py-2.5">
                          <button
                            onClick={() => openDeploy(m, v)}
                            className="btn-primary text-xs py-1 px-2.5"
                          >
                            <Rocket className="w-3.5 h-3.5" /> Deploy
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>
      )}

      <Modal
        open={Boolean(deployTarget)}
        onClose={() => setDeployTarget(null)}
        title={
          deployTarget
            ? `Deploy ${deployTarget.model.name} v${deployTarget.version.version_number}`
            : ''
        }
      >
        <form onSubmit={handleDeploy} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Deployment Name</label>
            <input
              className="input"
              required
              value={deployForm.name}
              onChange={(e) => setDeployForm({ ...deployForm, name: e.target.value })}
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Environment</label>
              <select
                className="input"
                value={deployForm.environment}
                onChange={(e) => setDeployForm({ ...deployForm, environment: e.target.value })}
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
                value={deployForm.latency_sla_ms}
                onChange={(e) => setDeployForm({ ...deployForm, latency_sla_ms: e.target.value })}
              />
            </div>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Drift Alert Threshold (PSI)</label>
            <input
              type="number"
              step="0.05"
              className="input"
              value={deployForm.drift_threshold}
              onChange={(e) => setDeployForm({ ...deployForm, drift_threshold: e.target.value })}
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={() => setDeployTarget(null)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Launch Deployment
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
