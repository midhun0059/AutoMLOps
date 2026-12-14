import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { FolderKanban, Plus, Trash2 } from 'lucide-react';
import { extractError, projectsApi } from '../api/client';
import DataTable from '../components/DataTable';
import Modal from '../components/Modal';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

export default function ProjectsPage() {
  const [data, setData] = useState({ items: [], total: 0 });
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [createOpen, setCreateOpen] = useState(false);
  const [form, setForm] = useState({
    name: '',
    description: '',
    default_task_type: '',
    tags: '',
  });
  const { addToast } = useToast();

  const load = async () => {
    setLoading(true);
    try {
      const res = await projectsApi.list({
        search: search || undefined,
        status: statusFilter || undefined,
        page,
        page_size: 15,
      });
      setData(res);
    } catch (err) {
      addToast(extractError(err, 'Failed to load projects'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [page, statusFilter, search]);

  const handleCreate = async (e) => {
    e.preventDefault();
    try {
      await projectsApi.create({
        name: form.name,
        description: form.description,
        default_task_type: form.default_task_type || null,
        tags: form.tags
          .split(',')
          .map((t) => t.trim())
          .filter(Boolean),
      });
      addToast('Project created', 'success');
      setCreateOpen(false);
      setForm({ name: '', description: '', default_task_type: '', tags: '' });
      load();
    } catch (err) {
      addToast(extractError(err, 'Failed to create project'), 'error');
    }
  };

  const handleToggleArchive = async (proj) => {
    const next = proj.status === 'active' ? 'archived' : 'active';
    try {
      await projectsApi.update(proj.id, { status: next });
      addToast(`Project marked ${next}`, 'success');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const handleDelete = async (proj) => {
    if (!window.confirm(`Delete project "${proj.name}" and all its resources?`)) return;
    try {
      await projectsApi.remove(proj.id);
      addToast('Project deleted', 'success');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const columns = [
    {
      key: 'name',
      label: 'Project',
      render: (r) => (
        <div>
          <Link to={`/projects/${r.id}`} className="font-semibold text-indigo-400 hover:underline">
            {r.name}
          </Link>
          <p className="text-xs text-slate-400 truncate max-w-xs">{r.description || 'No description'}</p>
        </div>
      ),
    },
    { key: 'status', label: 'Status', render: (r) => <StatusBadge status={r.status} /> },
    {
      key: 'counts',
      label: 'Resources',
      render: (r) => (
        <span className="text-xs text-slate-300">
          {r.dataset_count} datasets · {r.experiment_count} runs · {r.model_count} models ·{' '}
          {r.deployment_count} live
        </span>
      ),
    },
    {
      key: 'tags',
      label: 'Tags',
      render: (r) => (
        <div className="flex flex-wrap gap-1">
          {(r.tags || []).map((t) => (
            <span key={t} className="px-2 py-0.5 text-[11px] rounded bg-slate-800 text-slate-300">
              {t}
            </span>
          ))}
        </div>
      ),
    },
    {
      key: 'actions',
      label: 'Actions',
      render: (r) => (
        <div className="flex items-center gap-2">
          <Link to={`/projects/${r.id}`} className="btn-secondary text-xs py-1 px-2.5">
            Open
          </Link>
          <button
            onClick={() => handleToggleArchive(r)}
            className="btn-secondary text-xs py-1 px-2.5"
          >
            {r.status === 'active' ? 'Archive' : 'Activate'}
          </button>
          <button onClick={() => handleDelete(r)} className="btn-danger text-xs py-1 px-2">
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      ),
    },
  ];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <FolderKanban className="w-6 h-6 text-indigo-400" />
            Projects
          </h1>
          <p className="text-sm text-slate-400">
            Organize datasets, experiments, models, and deployments in isolated user workspaces
          </p>
        </div>
        <button onClick={() => setCreateOpen(true)} className="btn-primary">
          <Plus className="w-4 h-4" /> New Project
        </button>
      </div>

      <div className="flex flex-wrap gap-3 items-center">
        <select
          className="input w-44"
          value={statusFilter}
          onChange={(e) => {
            setStatusFilter(e.target.value);
            setPage(1);
          }}
        >
          <option value="">All Statuses</option>
          <option value="active">Active</option>
          <option value="archived">Archived</option>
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
        searchPlaceholder="Search projects..."
        loading={loading}
      />

      <Modal open={createOpen} onClose={() => setCreateOpen(false)} title="Create ML Project">
        <form onSubmit={handleCreate} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Project Name</label>
            <input
              className="input"
              required
              value={form.name}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
              placeholder="Customer Churn Prediction"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Description</label>
            <textarea
              className="input"
              rows={3}
              value={form.description}
              onChange={(e) => setForm({ ...form, description: e.target.value })}
              placeholder="Goals, problem statement, SLA requirements..."
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Default Task Type (optional)</label>
            <select
              className="input"
              value={form.default_task_type}
              onChange={(e) => setForm({ ...form, default_task_type: e.target.value })}
            >
              <option value="">Auto-detect per dataset</option>
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
              <option value="clustering">Clustering</option>
              <option value="dimensionality_reduction">Dimensionality Reduction</option>
              <option value="feature_selection">Feature Selection</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Tags (comma-separated)</label>
            <input
              className="input"
              value={form.tags}
              onChange={(e) => setForm({ ...form, tags: e.target.value })}
              placeholder="tabular, churn, prod"
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={() => setCreateOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Create Project
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
