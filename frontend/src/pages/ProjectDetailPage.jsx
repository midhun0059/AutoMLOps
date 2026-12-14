import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, Cpu, Database, FlaskConical, Layers, Rocket } from 'lucide-react';
import {
  datasetsApi,
  deploymentsApi,
  experimentsApi,
  extractError,
  projectsApi,
  registryApi,
} from '../api/client';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

export default function ProjectDetailPage() {
  const { projectId } = useParams();
  const [project, setProject] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [experiments, setExperiments] = useState([]);
  const [models, setModels] = useState([]);
  const [deployments, setDeployments] = useState([]);
  const [loading, setLoading] = useState(true);
  const { addToast } = useToast();

  useEffect(() => {
    const pid = Number(projectId);
    setLoading(true);
    Promise.all([
      projectsApi.get(pid),
      datasetsApi.list({ project_id: pid, page_size: 50 }),
      experimentsApi.list({ project_id: pid, page_size: 50 }),
      registryApi.listModels({ project_id: pid, page_size: 50 }),
      deploymentsApi.list({ project_id: pid, page_size: 50 }),
    ])
      .then(([p, d, e, m, dep]) => {
        setProject(p);
        setDatasets(d.items || []);
        setExperiments(e.items || []);
        setModels(m.items || []);
        setDeployments(dep.items || []);
      })
      .catch((err) => addToast(extractError(err, 'Failed to load project details'), 'error'))
      .finally(() => setLoading(false));
  }, [projectId]);

  if (loading) return <div className="text-slate-400 py-10 text-center">Loading project...</div>;
  if (!project) return <div className="text-rose-400 py-10 text-center">Project not found.</div>;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link to="/projects" className="text-xs text-slate-400 hover:text-white inline-flex items-center gap-1 mb-1">
            <ArrowLeft className="w-3.5 h-3.5" /> Back to Projects
          </Link>
          <div className="flex items-center gap-3">
            <h1 className="text-2xl font-bold text-white">{project.name}</h1>
            <StatusBadge status={project.status} />
          </div>
          <p className="text-sm text-slate-400 mt-1">{project.description || 'No description provided'}</p>
        </div>
        <div className="flex gap-2">
          <Link to={`/datasets?project=${project.id}`} className="btn-secondary">
            <Database className="w-4 h-4" /> Datasets
          </Link>
          <Link to={`/training?project=${project.id}`} className="btn-primary">
            <Cpu className="w-4 h-4" /> Train Model
          </Link>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-white flex items-center gap-2">
              <Database className="w-4 h-4 text-indigo-400" /> Datasets ({datasets.length})
            </h2>
            <Link to={`/datasets?project=${project.id}`} className="text-xs text-indigo-400">Manage</Link>
          </div>
          {datasets.length === 0 ? (
            <p className="text-xs text-slate-500">No datasets in this project.</p>
          ) : (
            <div className="space-y-2">
              {datasets.map((d) => (
                <Link
                  key={d.id}
                  to={`/datasets/${d.id}`}
                  className="flex items-center justify-between p-2.5 rounded-lg bg-slate-950/60 border border-slate-800 hover:border-indigo-500/40 text-xs"
                >
                  <span className="font-medium text-slate-200">{d.name}</span>
                  <span className="text-slate-400">
                    {d.row_count} rows × {d.column_count} cols
                  </span>
                </Link>
              ))}
            </div>
          )}
        </div>

        <div className="card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-white flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-cyan-400" /> Experiments ({experiments.length})
            </h2>
            <Link to="/experiments" className="text-xs text-indigo-400">Compare</Link>
          </div>
          {experiments.length === 0 ? (
            <p className="text-xs text-slate-500">No experiments run yet.</p>
          ) : (
            <div className="space-y-2 max-h-64 overflow-y-auto">
              {experiments.map((e) => (
                <div
                  key={e.id}
                  className="flex items-center justify-between p-2.5 rounded-lg bg-slate-950/60 border border-slate-800 text-xs"
                >
                  <div>
                    <p className="font-medium text-slate-200">{e.name}</p>
                    <p className="text-slate-400">{e.algorithm_name}</p>
                  </div>
                  <div className="flex items-center gap-2">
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
          )}
        </div>

        <div className="card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-emerald-400" /> Registered Models ({models.length})
            </h2>
            <Link to="/registry" className="text-xs text-indigo-400">Registry</Link>
          </div>
          {models.length === 0 ? (
            <p className="text-xs text-slate-500">No models registered yet.</p>
          ) : (
            <div className="space-y-2">
              {models.map((m) => (
                <div
                  key={m.id}
                  className="flex items-center justify-between p-2.5 rounded-lg bg-slate-950/60 border border-slate-800 text-xs"
                >
                  <span className="font-medium text-slate-200">{m.name}</span>
                  <span className="text-slate-400">
                    {m.version_count} versions {m.production_version ? `· Prod v${m.production_version}` : ''}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-white flex items-center gap-2">
              <Rocket className="w-4 h-4 text-amber-400" /> Deployments ({deployments.length})
            </h2>
            <Link to="/deployments" className="text-xs text-indigo-400">Serve</Link>
          </div>
          {deployments.length === 0 ? (
            <p className="text-xs text-slate-500">No active deployments.</p>
          ) : (
            <div className="space-y-2">
              {deployments.map((d) => (
                <div
                  key={d.id}
                  className="flex items-center justify-between p-2.5 rounded-lg bg-slate-950/60 border border-slate-800 text-xs"
                >
                  <span className="font-medium text-slate-200">{d.name}</span>
                  <div className="flex items-center gap-2">
                    <span className="text-slate-400">{d.request_count} reqs</span>
                    <StatusBadge status={d.status} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
