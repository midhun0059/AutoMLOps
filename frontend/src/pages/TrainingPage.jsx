import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { CheckSquare, Cpu, Play, Sparkles, Square } from 'lucide-react';
import { datasetsApi, extractError, mlApi, projectsApi } from '../api/client';
import StatusBadge from '../components/StatusBadge';
import { useToast } from '../context/ToastContext';

const TASK_LABELS = {
  classification: 'Classification (8 algorithms)',
  regression: 'Regression (8 algorithms)',
  clustering: 'Clustering (4 algorithms)',
  dimensionality_reduction: 'Dimensionality Reduction (2 algorithms)',
  feature_selection: 'Feature Selection (1 algorithm)',
};

export default function TrainingPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const { addToast } = useToast();

  const [projects, setProjects] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [algoCatalog, setAlgoCatalog] = useState([]);
  const [projectId, setProjectId] = useState(searchParams.get('project') || '');
  const [datasetId, setDatasetId] = useState(searchParams.get('dataset') || '');
  const [targetCol, setTargetCol] = useState(searchParams.get('target') || '');
  const [selectedFeatures, setSelectedFeatures] = useState([]);

  const [detection, setDetection] = useState(null);
  const [taskType, setTaskType] = useState('');
  const [recommendations, setRecommendations] = useState([]);

  const [selectedAlgos, setSelectedAlgos] = useState([]);
  const [hyperparams, setHyperparams] = useState({});
  const [prepConfig, setPrepConfig] = useState({
    missing_strategy: 'median',
    categorical_encoding: 'label_encode',
    scaling: 'standard',
  });
  const [testSize, setTestSize] = useState(0.2);
  const [randomSeed, setRandomSeed] = useState(42);
  const [runName, setRunName] = useState('');
  const [training, setTraining] = useState(false);
  const [results, setResults] = useState([]);

  useEffect(() => {
    Promise.all([projectsApi.list({ page_size: 100 }), mlApi.algorithms()])
      .then(([projRes, algoRes]) => {
        const items = projRes.items || [];
        setProjects(items);
        setAlgoCatalog(algoRes.algorithms || []);
        if (!projectId && items.length > 0) {
          setProjectId(String(items[0].id));
        }
      })
      .catch((err) => addToast(extractError(err, 'Failed to initialize training studio'), 'error'));
  }, []);

  useEffect(() => {
    if (!projectId) return;
    datasetsApi.list({ project_id: Number(projectId), page_size: 100 }).then((res) => {
      const items = res.items || [];
      setDatasets(items);
      if (items.length > 0 && !items.some((d) => String(d.id) === String(datasetId))) {
        setDatasetId(String(items[0].id));
      } else if (items.length === 0) {
        setDatasetId('');
      }
    });
  }, [projectId]);

  const currentDataset = datasets.find((d) => String(d.id) === String(datasetId));

  useEffect(() => {
    if (!currentDataset) return;
    const cols = currentDataset.columns || [];
    const defaultTarget =
      targetCol && cols.includes(targetCol) ? targetCol : cols[cols.length - 1] || '';
    if (defaultTarget !== targetCol) {
      setTargetCol(defaultTarget);
    }
    setSelectedFeatures(cols.filter((c) => c !== defaultTarget));
  }, [datasetId, datasets]);

  useEffect(() => {
    if (!datasetId) return;
    mlApi
      .detectTask({
        dataset_id: Number(datasetId),
        target_column: targetCol || null,
        override_task_type: taskType || null,
      })
      .then((res) => {
        setDetection(res);
        const eff = res.effective_task_type;
        if (!taskType) setTaskType(eff);
      })
      .catch(() => {});
  }, [datasetId, targetCol]);

  useEffect(() => {
    if (!datasetId || !taskType) return;
    mlApi
      .recommend({
        dataset_id: Number(datasetId),
        task_type: taskType,
        target_column: targetCol || null,
      })
      .then((res) => {
        const recs = res.recommendations || [];
        setRecommendations(recs);
        if (recs.length > 0) {
          setSelectedAlgos([recs[0].algorithm_key]);
        } else {
          setSelectedAlgos([]);
        }
      })
      .catch(() => {});
  }, [datasetId, taskType, targetCol]);

  const taskAlgos = algoCatalog.filter((a) => a.task_type === taskType);

  const toggleAlgo = (key) => {
    setSelectedAlgos((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  };

  const selectAllTaskAlgos = () => {
    setSelectedAlgos(taskAlgos.map((a) => a.key));
  };

  const updateHyperparam = (algoKey, hpName, value) => {
    setHyperparams((prev) => ({
      ...prev,
      [algoKey]: {
        ...(prev[algoKey] || {}),
        [hpName]: value,
      },
    }));
  };

  const handleTrain = async (e) => {
    e.preventDefault();
    if (!projectId || !datasetId || selectedAlgos.length === 0) {
      addToast('Select a project, dataset, and at least one algorithm', 'error');
      return;
    }
    setTraining(true);
    setResults([]);
    try {
      if (selectedAlgos.length === 1) {
        const key = selectedAlgos[0];
        const exp = await mlApi.train({
          project_id: Number(projectId),
          dataset_id: Number(datasetId),
          name: runName || null,
          task_type: taskType,
          target_column: targetCol || null,
          feature_columns: selectedFeatures,
          algorithm_key: key,
          hyperparameters: hyperparams[key] || {},
          preprocessing_config: prepConfig,
          test_size: Number(testSize),
          random_seed: Number(randomSeed),
        });
        setResults([exp]);
        addToast(
          exp.status === 'completed'
            ? `Trained ${exp.algorithm_name} (${exp.primary_metric_name}: ${exp.primary_metric_value})`
            : `Training failed: ${exp.error_message}`,
          exp.status === 'completed' ? 'success' : 'error'
        );
      } else {
        const batch = await mlApi.trainBatch({
          project_id: Number(projectId),
          dataset_id: Number(datasetId),
          name_prefix: runName || null,
          task_type: taskType,
          target_column: targetCol || null,
          feature_columns: selectedFeatures,
          algorithms: selectedAlgos.map((k) => ({
            algorithm_key: k,
            hyperparameters: hyperparams[k] || {},
          })),
          preprocessing_config: prepConfig,
          test_size: Number(testSize),
          random_seed: Number(randomSeed),
        });
        setResults(batch.experiments || []);
        addToast(
          `Sequential training finished: ${batch.completed_runs}/${batch.total_runs} succeeded`,
          batch.failed_runs === 0 ? 'success' : 'info'
        );
      }
    } catch (err) {
      addToast(extractError(err, 'Training failed'), 'error');
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <Cpu className="w-6 h-6 text-indigo-400" />
            ML Training Studio
          </h1>
          <p className="text-sm text-slate-400">
            Automatic task detection, algorithm recommendation, hyperparameter tuning, and sequential multi-algorithm training across all 23 algorithms
          </p>
        </div>
      </div>

      <form onSubmit={handleTrain} className="space-y-6">
        {/* Step 1: Dataset & Task Configuration */}
        <div className="card p-5 space-y-4">
          <h2 className="font-semibold text-white">1. Dataset, Target & Task Selection</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Project</label>
              <select
                className="input"
                value={projectId}
                onChange={(e) => setProjectId(e.target.value)}
              >
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Dataset</label>
              <select
                className="input"
                value={datasetId}
                onChange={(e) => {
                  setDatasetId(e.target.value);
                  setTaskType('');
                }}
              >
                {datasets.length === 0 && <option value="">No datasets in project</option>}
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.row_count}×{d.column_count})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Target Column</label>
              <select
                className="input"
                value={targetCol}
                onChange={(e) => {
                  const t = e.target.value;
                  setTargetCol(t);
                  setTaskType('');
                  if (currentDataset) {
                    setSelectedFeatures(currentDataset.columns.filter((c) => c !== t));
                  }
                }}
              >
                <option value="">None (Unsupervised)</option>
                {(currentDataset?.columns || []).map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">
                ML Task Type {detection?.detected_task_type && `(Auto: ${detection.detected_task_type})`}
              </label>
              <select
                className="input"
                value={taskType}
                onChange={(e) => setTaskType(e.target.value)}
              >
                {Object.entries(TASK_LABELS).map(([k, lbl]) => (
                  <option key={k} value={k}>
                    {lbl}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {detection && (
            <div className="p-3 rounded-lg bg-indigo-950/30 border border-indigo-500/30 text-xs text-indigo-200 flex items-start gap-2">
              <Sparkles className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
              <div>
                <strong>Auto-Detection:</strong> {detection.reasons?.join(' ')}
                {taskType && taskType !== detection.detected_task_type && (
                  <span className="ml-2 text-amber-300">(Manual override active: {taskType})</span>
                )}
              </div>
            </div>
          )}

          {currentDataset && (
            <div>
              <label className="block text-xs text-slate-400 mb-1.5">
                Feature Columns ({selectedFeatures.length} selected)
              </label>
              <div className="flex flex-wrap gap-1.5">
                {currentDataset.columns
                  .filter((c) => c !== targetCol)
                  .map((col) => {
                    const active = selectedFeatures.includes(col);
                    return (
                      <button
                        type="button"
                        key={col}
                        onClick={() =>
                          setSelectedFeatures((prev) =>
                            prev.includes(col) ? prev.filter((x) => x !== col) : [...prev, col]
                          )
                        }
                        className={`px-2.5 py-1 rounded text-xs border ${
                          active
                            ? 'bg-indigo-600/20 border-indigo-500/40 text-indigo-200'
                            : 'bg-slate-900 border-slate-800 text-slate-500'
                        }`}
                      >
                        {col}
                      </button>
                    );
                  })}
              </div>
            </div>
          )}
        </div>

        {/* Step 2: Recommended & All Algorithms + Hyperparameters */}
        <div className="card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-semibold text-white">
                2. Select Algorithms & Tune Hyperparameters ({selectedAlgos.length} selected)
              </h2>
              <p className="text-xs text-slate-400">
                Select one algorithm for a single run, or multiple algorithms for sequential batch training & comparison
              </p>
            </div>
            <div className="flex gap-2">
              <button type="button" onClick={selectAllTaskAlgos} className="btn-secondary text-xs">
                Select All ({taskAlgos.length})
              </button>
              <button type="button" onClick={() => setSelectedAlgos([])} className="btn-secondary text-xs">
                Clear
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {taskAlgos.map((algo) => {
              const rec = recommendations.find((r) => r.algorithm_key === algo.key);
              const isSelected = selectedAlgos.includes(algo.key);
              return (
                <div
                  key={algo.key}
                  className={`rounded-xl border p-4 transition-colors ${
                    isSelected
                      ? 'bg-indigo-950/25 border-indigo-500/50'
                      : 'bg-slate-950/60 border-slate-800'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => toggleAlgo(algo.key)}
                      className="flex items-start gap-2.5 text-left flex-1"
                    >
                      {isSelected ? (
                        <CheckSquare className="w-4 h-4 text-indigo-400 mt-0.5 shrink-0" />
                      ) : (
                        <Square className="w-4 h-4 text-slate-500 mt-0.5 shrink-0" />
                      )}
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-sm text-white">{algo.name}</span>
                          {rec && (
                            <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px] font-medium">
                              Fit {rec.score}%
                            </span>
                          )}
                          <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">
                            {algo.engine}
                          </span>
                        </div>
                        <p className="text-xs text-slate-400 mt-1">{rec?.rationale || algo.description}</p>
                      </div>
                    </button>
                  </div>

                  {isSelected && algo.hyperparameters.length > 0 && (
                    <div className="mt-3 pt-3 border-t border-slate-800 grid grid-cols-2 gap-2.5">
                      {algo.hyperparameters.map((hp) => {
                        const val =
                          hyperparams[algo.key]?.[hp.name] !== undefined
                            ? hyperparams[algo.key][hp.name]
                            : hp.default;
                        return (
                          <div key={hp.name}>
                            <label className="block text-[11px] text-slate-400 mb-0.5">
                              {hp.name}
                            </label>
                            {hp.type === 'select' ? (
                              <select
                                className="input py-1 text-xs"
                                value={val}
                                onChange={(e) => updateHyperparam(algo.key, hp.name, e.target.value)}
                              >
                                {hp.options.map((opt) => (
                                  <option key={opt} value={opt}>
                                    {opt}
                                  </option>
                                ))}
                              </select>
                            ) : hp.type === 'bool' ? (
                              <select
                                className="input py-1 text-xs"
                                value={String(val)}
                                onChange={(e) =>
                                  updateHyperparam(algo.key, hp.name, e.target.value === 'true')
                                }
                              >
                                <option value="true">true</option>
                                <option value="false">false</option>
                              </select>
                            ) : (
                              <input
                                type="number"
                                step={hp.type === 'float' ? 'any' : '1'}
                                min={hp.min}
                                max={hp.max}
                                className="input py-1 text-xs"
                                value={val}
                                onChange={(e) => updateHyperparam(algo.key, hp.name, e.target.value)}
                              />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Step 3: Reproducibility & Preprocessing */}
        <div className="card p-5 space-y-4">
          <h2 className="font-semibold text-white">3. Preprocessing, Split & Reproducibility</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
            <div className="lg:col-span-2">
              <label className="block text-xs text-slate-400 mb-1">Experiment Name (optional)</label>
              <input
                className="input"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                placeholder="Auto-generated if blank"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Imputation</label>
              <select
                className="input"
                value={prepConfig.missing_strategy}
                onChange={(e) => setPrepConfig({ ...prepConfig, missing_strategy: e.target.value })}
              >
                <option value="median">Median</option>
                <option value="mean">Mean</option>
                <option value="constant">Constant</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Scaling</label>
              <select
                className="input"
                value={prepConfig.scaling}
                onChange={(e) => setPrepConfig({ ...prepConfig, scaling: e.target.value })}
              >
                <option value="standard">Standard</option>
                <option value="minmax">MinMax</option>
                <option value="robust">Robust</option>
                <option value="none">None</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Test Split</label>
              <input
                type="number"
                step="0.05"
                min="0.1"
                max="0.5"
                className="input"
                value={testSize}
                onChange={(e) => setTestSize(e.target.value)}
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Random Seed</label>
              <input
                type="number"
                className="input"
                value={randomSeed}
                onChange={(e) => setRandomSeed(e.target.value)}
              />
            </div>
          </div>

          <div className="flex justify-end gap-3 pt-2">
            <button
              type="submit"
              disabled={training || !datasetId || selectedAlgos.length === 0}
              className="btn-primary px-6 py-2.5"
            >
              <Play className="w-4 h-4" />
              {training
                ? 'Training in Progress...'
                : selectedAlgos.length > 1
                ? `Run Sequential Training (${selectedAlgos.length} models)`
                : 'Start Training Run'}
            </button>
          </div>
        </div>
      </form>

      {/* Training Results */}
      {results.length > 0 && (
        <div className="card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-white">Training Results</h2>
            <button
              onClick={() => navigate('/experiments')}
              className="btn-secondary text-xs"
            >
              Open Experiments & Comparison →
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400 uppercase border-b border-slate-800">
                <tr>
                  <th className="px-3 py-2">ID</th>
                  <th className="px-3 py-2">Algorithm</th>
                  <th className="px-3 py-2">Engine</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Primary Metric</th>
                  <th className="px-3 py-2">All Metrics</th>
                  <th className="px-3 py-2">Duration</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {results.map((r) => (
                  <tr key={r.id}>
                    <td className="px-3 py-2 font-mono">#{r.id}</td>
                    <td className="px-3 py-2 font-medium text-white">{r.algorithm_name}</td>
                    <td className="px-3 py-2 text-slate-400">{r.engine_used}</td>
                    <td className="px-3 py-2">
                      <StatusBadge status={r.status} />
                    </td>
                    <td className="px-3 py-2 font-mono text-indigo-300">
                      {r.primary_metric_name}: {r.primary_metric_value ?? '—'}
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-300">
                      {Object.entries(r.metrics || {})
                        .map(([k, v]) => `${k}=${v}`)
                        .join(' · ')}
                    </td>
                    <td className="px-3 py-2 text-slate-400">{r.duration_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
