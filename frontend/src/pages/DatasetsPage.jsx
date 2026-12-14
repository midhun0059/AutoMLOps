import React, { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Database, Eye, Sparkles, Trash2, Upload } from 'lucide-react';
import { datasetsApi, extractError, projectsApi } from '../api/client';
import DataTable from '../components/DataTable';
import Modal from '../components/Modal';
import { useToast } from '../context/ToastContext';

export default function DatasetsPage() {
  const [searchParams] = useSearchParams();
  const [projects, setProjects] = useState([]);
  const [selectedProject, setSelectedProject] = useState(searchParams.get('project') || '');
  const [data, setData] = useState({ items: [], total: 0 });
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);

  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadForm, setUploadForm] = useState({ project_id: '', name: '', file: null });
  const [uploading, setUploading] = useState(false);

  const [sampleOpen, setSampleOpen] = useState(false);
  const [sampleForm, setSampleForm] = useState({ project_id: '', sample_type: 'classification', name: '' });

  const { addToast } = useToast();

  useEffect(() => {
    projectsApi.list({ page_size: 100 }).then((r) => {
      const items = r.items || [];
      setProjects(items);
      if (items.length > 0 && !uploadForm.project_id) {
        const defaultId = selectedProject || String(items[0].id);
        setUploadForm((f) => ({ ...f, project_id: defaultId }));
        setSampleForm((f) => ({ ...f, project_id: defaultId }));
      }
    });
  }, []);

  const load = async () => {
    setLoading(true);
    try {
      const res = await datasetsApi.list({
        project_id: selectedProject ? Number(selectedProject) : undefined,
        search: search || undefined,
        page,
        page_size: 15,
      });
      setData(res);
    } catch (err) {
      addToast(extractError(err, 'Failed to load datasets'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [selectedProject, search, page]);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!uploadForm.file) return;
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append('project_id', uploadForm.project_id);
      if (uploadForm.name) fd.append('name', uploadForm.name);
      fd.append('file', uploadForm.file);
      await datasetsApi.upload(fd);
      addToast('Dataset uploaded and validated', 'success');
      setUploadOpen(false);
      setUploadForm((f) => ({ ...f, name: '', file: null }));
      load();
    } catch (err) {
      addToast(extractError(err, 'Upload failed'), 'error');
    } finally {
      setUploading(false);
    }
  };

  const handleCreateSample = async (e) => {
    e.preventDefault();
    try {
      await datasetsApi.createSample({
        project_id: Number(sampleForm.project_id),
        sample_type: sampleForm.sample_type,
        name: sampleForm.name || null,
      });
      addToast('Sample dataset generated', 'success');
      setSampleOpen(false);
      load();
    } catch (err) {
      addToast(extractError(err, 'Failed to generate sample dataset'), 'error');
    }
  };

  const handleDelete = async (ds) => {
    if (!window.confirm(`Delete dataset "${ds.name}"?`)) return;
    try {
      await datasetsApi.remove(ds.id);
      addToast('Dataset deleted', 'success');
      load();
    } catch (err) {
      addToast(extractError(err), 'error');
    }
  };

  const columns = [
    {
      key: 'name',
      label: 'Dataset',
      render: (r) => (
        <div>
          <Link to={`/datasets/${r.id}`} className="font-semibold text-indigo-400 hover:underline">
            {r.name}
          </Link>
          <p className="text-xs text-slate-400">
            {r.original_filename} · {r.file_format.toUpperCase()}
            {r.is_preprocessed && (
              <span className="ml-2 px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px]">
                Preprocessed
              </span>
            )}
          </p>
        </div>
      ),
    },
    {
      key: 'shape',
      label: 'Shape',
      render: (r) => (
        <span className="text-xs font-mono text-slate-300">
          {r.row_count} rows × {r.column_count} cols
        </span>
      ),
    },
    {
      key: 'missing',
      label: 'Missing Cells',
      render: (r) => (
        <span className={`text-xs ${r.missing_values_count > 0 ? 'text-amber-300' : 'text-emerald-300'}`}>
          {r.missing_values_count}
        </span>
      ),
    },
    {
      key: 'size',
      label: 'Size',
      render: (r) => <span className="text-xs text-slate-400">{(r.file_size_bytes / 1024).toFixed(1)} KB</span>,
    },
    {
      key: 'actions',
      label: 'Actions',
      render: (r) => (
        <div className="flex items-center gap-2">
          <Link to={`/datasets/${r.id}`} className="btn-secondary text-xs py-1 px-2.5">
            <Eye className="w-3.5 h-3.5" /> Explore & Prep
          </Link>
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
            <Database className="w-6 h-6 text-indigo-400" />
            Datasets & Preprocessing
          </h1>
          <p className="text-sm text-slate-400">
            Upload CSV/TSV/JSON datasets, explore statistical profiles, and run preprocessing pipelines
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => setSampleOpen(true)}
            disabled={projects.length === 0}
            className="btn-secondary"
          >
            <Sparkles className="w-4 h-4" /> Sample Dataset
          </button>
          <button
            onClick={() => setUploadOpen(true)}
            disabled={projects.length === 0}
            className="btn-primary"
          >
            <Upload className="w-4 h-4" /> Upload Dataset
          </button>
        </div>
      </div>

      {projects.length === 0 && (
        <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 text-sm text-amber-200">
          Create a project first in{' '}
          <Link to="/projects" className="underline font-semibold">
            Projects
          </Link>{' '}
          before uploading datasets.
        </div>
      )}

      <div className="flex flex-wrap gap-3">
        <select
          className="input w-56"
          value={selectedProject}
          onChange={(e) => {
            setSelectedProject(e.target.value);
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
        searchPlaceholder="Search datasets..."
        loading={loading}
      />

      <Modal open={uploadOpen} onClose={() => setUploadOpen(false)} title="Upload Dataset (CSV / TSV / JSON)">
        <form onSubmit={handleUpload} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Project</label>
            <select
              className="input"
              required
              value={uploadForm.project_id}
              onChange={(e) => setUploadForm({ ...uploadForm, project_id: e.target.value })}
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Dataset Name (optional)</label>
            <input
              className="input"
              value={uploadForm.name}
              onChange={(e) => setUploadForm({ ...uploadForm, name: e.target.value })}
              placeholder="Defaults to filename"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">File (.csv, .tsv, .json)</label>
            <input
              type="file"
              accept=".csv,.tsv,.json"
              required
              className="input"
              onChange={(e) => setUploadForm({ ...uploadForm, file: e.target.files?.[0] || null })}
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={() => setUploadOpen(false)}>
              Cancel
            </button>
            <button type="submit" disabled={uploading} className="btn-primary">
              {uploading ? 'Uploading...' : 'Upload & Validate'}
            </button>
          </div>
        </form>
      </Modal>

      <Modal open={sampleOpen} onClose={() => setSampleOpen(false)} title="Generate Sample Dataset">
        <form onSubmit={handleCreateSample} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Project</label>
            <select
              className="input"
              required
              value={sampleForm.project_id}
              onChange={(e) => setSampleForm({ ...sampleForm, project_id: e.target.value })}
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Sample Type</label>
            <select
              className="input"
              value={sampleForm.sample_type}
              onChange={(e) => setSampleForm({ ...sampleForm, sample_type: e.target.value })}
            >
              <option value="classification">Classification (Botanical Multi-Class)</option>
              <option value="regression">Regression (Housing Price Prediction)</option>
              <option value="clustering">Clustering (Customer Segmentation)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Custom Name (optional)</label>
            <input
              className="input"
              value={sampleForm.name}
              onChange={(e) => setSampleForm({ ...sampleForm, name: e.target.value })}
              placeholder="Leave blank for default name"
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={() => setSampleOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Generate Dataset
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
