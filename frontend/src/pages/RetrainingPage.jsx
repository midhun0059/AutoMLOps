import React, { useEffect, useState } from 'react';
import { Check, Play, Plus, RefreshCw, ShieldCheck, Trash2, X } from 'lucide-react';
import {
  datasetsApi,
  deploymentsApi,
  extractError,
  registryApi,
  retrainingApi,
} from '../api/client';
import Modal from '../components/Modal';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

export default function RetrainingPage() {
  const { addToast } = useToast();
  const [policies, setPolicies] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [models, setModels] = useState([]);
  const [deployments, setDeployments] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [loading, setLoading] = useState(true);

  const [policyOpen, setPolicyOpen] = useState(false);
  const [policyForm, setPolicyForm] = useState({
    name: 'Drift & SLA Auto-Retrain',
    registered_model_id: '',
    deployment_id: '',
    dataset_id: '',
    drift_threshold: 0.25,
    latency_threshold_ms: 300,
    error_rate_threshold: 0.1,
    min_predictions: 3,
    max_model_age_days: 30,
    auto_approve: false,
    auto_promote: false,
  });

  const [triggerOpen, setTriggerOpen] = useState(false);
  const [triggerForm, setTriggerForm] = useState({
    registered_model_id: '',
    deployment_id: '',
    dataset_id: '',
    trigger_reason: 'Scheduled / manual refresh',
    auto_approve: false,
    auto_promote: false,
  });

  const load = async () => {
    setLoading(true);
    try {
      const [polRes, jobRes, modRes, depRes, dsRes] = await Promise.all([
        retrainingApi.listPolicies(),
        retrainingApi.listJobs(),
        registryApi.listModels({ page_size: 50 }),
        deploymentsApi.list({ page_size: 50 }),
        datasetsApi.list({ page_size: 50 }),
      ]);
      setPolicies(polRes.items || []);
      setJobs(jobRes.items || []);
      const mItems = modRes.items || [];
      setModels(mItems);
      setDeployments(depRes.items || []);
      setDatasets(dsRes.items || []);
      if (mItems.length > 0 && !policyForm.registered_model_id) {
        setPolicyForm((f) => ({ ...f, registered_model_id: String(mItems[0].id) }));
        setTriggerForm((f) => ({ ...f, registered_model_id: String(mItems[0].id) }));
      }
    } catch (err) {
      addToast(extractError(err, 'Failed to load retraining console'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleCreatePolicy = async (e) => {
    e.preventDefault();
    const m = models.find((x) => String(x.id) === String(policyForm.registered_model_id));
    if (!m) return;
    try {
      await retrainingApi.createPolicy({
        project_id: m.project_id,
        registered_model_id: m.id,
        deployment_id: policyForm.deployment_id ? Number(policyForm.deployment_id) : null,
        dataset_id: policyForm.dataset_id ? Number(policyForm.dataset_id) : null,
        name: policyForm.name,
        enabled: true,
        drift_threshold: Number(policyForm.drift_threshold),
        latency_threshold_ms: Number(policyForm.latency_threshold_ms),
        error_rate_threshold: Number(policyForm.error_rate_threshold),
        min_predictions: Number(policyForm.min_predictions),
        max_model_age_days: Number(policyForm.max_model_age_days),
        auto_approve: policyForm.auto_approve,
        auto_promote: policyForm.auto_promote,
      });
      addToast('Retraining policy created', 'success');
      setPolicyOpen(false);
      load();
    } catch (err) {
      addToast(extractError(err, 'Failed to create policy'), 'error');
    }
  };

  const handleEvaluate = async () => {
    try {
      const res = await retrainingApi.evaluate();
      addToast(
        `Evaluated ${res.evaluated_policies} policies · ${res.triggered_jobs.length} jobs triggered`,
        'info'
      );
      load();
    } catch (err) {
      addToast(extractError(err, 'Evaluation failed'), 'error');
    }
  };

  const handleTrigger = async (e) => {
    e.preventDefault();
    try {
      await retrainingApi.trigger({
        registered_model_id: Number(triggerForm.registered_model_id),
        deployment_id: triggerForm.deployment_id ? Number(triggerForm.deployment_id) : null,
        dataset_id: triggerForm.dataset_id ? Number(triggerForm.dataset_id) : null,
        trigger_reason: triggerForm.trigger_reason,
        auto_approve: triggerForm.auto_approve,
        auto_promote: triggerForm.auto_promote,
      });
      addToast('Retraining job created', 'success');
      setTriggerOpen(false);
      load();
    } catch (err) {
      addToast(extractError(err, 'Failed to trigger retraining'), 'error');
    }
  };

  const handleApprove = async (job, promote = true) => {
    try {
      await retrainingApi.approveJob(job.id, {
        notes: promote ? 'Approved and promoted via console' : 'Approved to Staging',
        promote_to_production: promote,
      });
      addToast(
        promote ? 'Retrained and promoted to Production' : 'Retrained to Staging',
        'success'
      );
      load();
    } catch (err) {
      addToast(extractError(err, 'Retraining execution failed'), 'error');
    }
  };

  const handlePromote = async (job) => {
    try {
      await retrainingApi.promoteJob(job.id);
      addToast('New version promoted to Production and deployment updated', 'success');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const handleReject = async (job) => {
    try {
      await retrainingApi.rejectJob(job.id, { notes: 'Rejected by user' });
      addToast('Retraining job rejected', 'info');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const handleDeletePolicy = async (id) => {
    try {
      await retrainingApi.deletePolicy(id);
      addToast('Policy deleted', 'success');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <RefreshCw className="w-6 h-6 text-indigo-400" />
            Automatic Retraining & Approval
          </h1>
          <p className="text-sm text-slate-400">
            Configure drift/latency/error thresholds, evaluate policies, approve retraining jobs, and promote versions
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button onClick={handleEvaluate} className="btn-secondary">
            <Play className="w-4 h-4" /> Evaluate Thresholds Now
          </button>
          <button
            onClick={() => setTriggerOpen(true)}
            disabled={models.length === 0}
            className="btn-secondary"
          >
            Trigger Retrain
          </button>
          <button
            onClick={() => setPolicyOpen(true)}
            disabled={models.length === 0}
            className="btn-primary"
          >
            <Plus className="w-4 h-4" /> New Policy
          </button>
        </div>
      </div>

      {/* Policies */}
      <div className="card overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 font-semibold text-white">
          Configured Retraining Policies ({policies.length})
        </div>
        {loading ? (
          <div className="p-6 text-center text-slate-400">Loading...</div>
        ) : policies.length === 0 ? (
          <div className="p-6 text-center text-sm text-slate-500">
            No retraining policies configured yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-3 py-2">Policy</th>
                  <th className="px-3 py-2">Model / Deployment</th>
                  <th className="px-3 py-2">Thresholds</th>
                  <th className="px-3 py-2">Automation</th>
                  <th className="px-3 py-2">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {policies.map((p) => (
                  <tr key={p.id}>
                    <td className="px-3 py-2.5 font-medium text-white">{p.name}</td>
                    <td className="px-3 py-2.5 text-slate-300">
                      {p.registered_model_name}
                      {p.deployment_name ? ` · ${p.deployment_name}` : ''}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-300">
                      drift ≥ {p.drift_threshold} · p95 ≥ {p.latency_threshold_ms}ms · min preds{' '}
                      {p.min_predictions}
                    </td>
                    <td className="px-3 py-2.5 text-slate-400">
                      {p.auto_approve ? 'Auto-Approve' : 'Manual Approval'} ·{' '}
                      {p.auto_promote ? 'Auto-Promote' : 'Manual Promote'}
                    </td>
                    <td className="px-3 py-2.5">
                      <button
                        onClick={() => handleDeletePolicy(p.id)}
                        className="btn-danger text-xs py-1 px-2"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Retraining Jobs Queue */}
      <div className="card overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 font-semibold text-white">
          Retraining Approval Queue & History ({jobs.length})
        </div>
        {jobs.length === 0 ? (
          <div className="p-6 text-center text-sm text-slate-500">
            No retraining jobs triggered yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-3 py-2">Job</th>
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2">Trigger Reason</th>
                  <th className="px-3 py-2">Version Comparison</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {jobs.map((j) => (
                  <tr key={j.id}>
                    <td className="px-3 py-2.5 font-mono">#{j.id}</td>
                    <td className="px-3 py-2.5 font-medium text-white">{j.registered_model_name}</td>
                    <td className="px-3 py-2.5 text-slate-300 max-w-xs">{j.trigger_reason}</td>
                    <td className="px-3 py-2.5 font-mono text-slate-300">
                      v{j.source_version_number} ({j.source_metric_value ?? '—'})
                      {j.new_version_number && (
                        <span className="text-emerald-300">
                          {' '}
                          → v{j.new_version_number} ({j.new_metric_value ?? '—'})
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={j.status} />
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex flex-wrap gap-1.5">
                        {j.status === 'pending_approval' && (
                          <>
                            <button
                              onClick={() => handleApprove(j, true)}
                              className="btn-primary text-xs py-1 px-2"
                            >
                              <Check className="w-3.5 h-3.5" /> Approve & Promote
                            </button>
                            <button
                              onClick={() => handleApprove(j, false)}
                              className="btn-secondary text-xs py-1 px-2"
                            >
                              Approve (Staging)
                            </button>
                            <button
                              onClick={() => handleReject(j)}
                              className="btn-danger text-xs py-1 px-2"
                            >
                              <X className="w-3.5 h-3.5" /> Reject
                            </button>
                          </>
                        )}
                        {j.status === 'completed' && (
                          <button
                            onClick={() => handlePromote(j)}
                            className="btn-primary text-xs py-1 px-2"
                          >
                            <ShieldCheck className="w-3.5 h-3.5" /> Promote to Production
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Create Policy Modal */}
      <Modal open={policyOpen} onClose={() => setPolicyOpen(false)} title="Create Retraining Policy">
        <form onSubmit={handleCreatePolicy} className="space-y-3">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Policy Name</label>
            <input
              className="input"
              required
              value={policyForm.name}
              onChange={(e) => setPolicyForm({ ...policyForm, name: e.target.value })}
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Registered Model</label>
            <select
              className="input"
              value={policyForm.registered_model_id}
              onChange={(e) =>
                setPolicyForm({ ...policyForm, registered_model_id: e.target.value })
              }
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Linked Deployment</label>
              <select
                className="input"
                value={policyForm.deployment_id}
                onChange={(e) => setPolicyForm({ ...policyForm, deployment_id: e.target.value })}
              >
                <option value="">Latest deployment</option>
                {deployments.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Training Dataset</label>
              <select
                className="input"
                value={policyForm.dataset_id}
                onChange={(e) => setPolicyForm({ ...policyForm, dataset_id: e.target.value })}
              >
                <option value="">Original dataset</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Drift Threshold</label>
              <input
                type="number"
                step="0.05"
                className="input"
                value={policyForm.drift_threshold}
                onChange={(e) => setPolicyForm({ ...policyForm, drift_threshold: e.target.value })}
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Latency (ms)</label>
              <input
                type="number"
                className="input"
                value={policyForm.latency_threshold_ms}
                onChange={(e) =>
                  setPolicyForm({ ...policyForm, latency_threshold_ms: e.target.value })
                }
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Min Preds</label>
              <input
                type="number"
                className="input"
                value={policyForm.min_predictions}
                onChange={(e) => setPolicyForm({ ...policyForm, min_predictions: e.target.value })}
              />
            </div>
          </div>
          <div className="flex gap-4 pt-1 text-xs text-slate-300">
            <label className="inline-flex items-center gap-2">
              <input
                type="checkbox"
                checked={policyForm.auto_approve}
                onChange={(e) => setPolicyForm({ ...policyForm, auto_approve: e.target.checked })}
              />
              Auto-Approve Retraining
            </label>
            <label className="inline-flex items-center gap-2">
              <input
                type="checkbox"
                checked={policyForm.auto_promote}
                onChange={(e) => setPolicyForm({ ...policyForm, auto_promote: e.target.checked })}
              />
              Auto-Promote to Production
            </label>
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <button type="button" className="btn-secondary" onClick={() => setPolicyOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Save Policy
            </button>
          </div>
        </form>
      </Modal>

      {/* Trigger Manual Retrain Modal */}
      <Modal open={triggerOpen} onClose={() => setTriggerOpen(false)} title="Trigger Retraining Job">
        <form onSubmit={handleTrigger} className="space-y-3">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Registered Model</label>
            <select
              className="input"
              value={triggerForm.registered_model_id}
              onChange={(e) =>
                setTriggerForm({ ...triggerForm, registered_model_id: e.target.value })
              }
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Dataset Override (optional)</label>
            <select
              className="input"
              value={triggerForm.dataset_id}
              onChange={(e) => setTriggerForm({ ...triggerForm, dataset_id: e.target.value })}
            >
              <option value="">Use original training dataset</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Reason</label>
            <input
              className="input"
              required
              value={triggerForm.trigger_reason}
              onChange={(e) => setTriggerForm({ ...triggerForm, trigger_reason: e.target.value })}
            />
          </div>
          <div className="flex gap-4 pt-1 text-xs text-slate-300">
            <label className="inline-flex items-center gap-2">
              <input
                type="checkbox"
                checked={triggerForm.auto_approve}
                onChange={(e) => setTriggerForm({ ...triggerForm, auto_approve: e.target.checked })}
              />
              Approve & Run Immediately
            </label>
            <label className="inline-flex items-center gap-2">
              <input
                type="checkbox"
                checked={triggerForm.auto_promote}
                onChange={(e) => setTriggerForm({ ...triggerForm, auto_promote: e.target.checked })}
              />
              Promote to Production
            </label>
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <button type="button" className="btn-secondary" onClick={() => setTriggerOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Create Retraining Job
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
