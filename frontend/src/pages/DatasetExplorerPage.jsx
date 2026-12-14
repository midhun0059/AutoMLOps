import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, Cpu, Sliders, Sparkles } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { datasetsApi, extractError, mlApi } from '../api/client';
import { useToast } from '../context/ToastContext';

export default function DatasetExplorerPage() {
  const { datasetId } = useParams();
  const navigate = useNavigate();
  const { addToast } = useToast();

  const [dataset, setDataset] = useState(null);
  const [preview, setPreview] = useState(null);
  const [explore, setExplore] = useState(null);
  const [targetCol, setTargetCol] = useState('');
  const [taskDetect, setTaskDetect] = useState(null);
  const [tab, setTab] = useState('explore');
  const [loading, setLoading] = useState(true);
  const [selectedHistCol, setSelectedHistCol] = useState('');

  const [prepForm, setPrepForm] = useState({
    name: '',
    drop_columns: [],
    remove_duplicates: true,
    missing_strategy: 'median',
    categorical_encoding: 'label_encode',
    scaling: 'standard',
    clip_outliers: false,
    outlier_iqr_factor: 1.5,
  });
  const [prepping, setPrepping] = useState(false);

  const loadAll = async (tgt = '') => {
    setLoading(true);
    try {
      const id = Number(datasetId);
      const [ds, prev, exp] = await Promise.all([
        datasetsApi.get(id),
        datasetsApi.preview(id, { limit: 30, offset: 0 }),
        datasetsApi.explore(id, tgt ? { target_column: tgt } : {}),
      ]);
      setDataset(ds);
      setPreview(prev);
      setExplore(exp);
      if (!selectedHistCol && exp.column_profiles?.length) {
        const firstNum = exp.column_profiles.find((p) => p.histogram);
        setSelectedHistCol(firstNum ? firstNum.column : exp.column_profiles[0].column);
      }
      const td = await mlApi.detectTask({
        dataset_id: id,
        target_column: tgt || null,
      });
      setTaskDetect(td);
    } catch (err) {
      addToast(extractError(err, 'Failed to explore dataset'), 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll(targetCol);
  }, [datasetId]);

  const handleTargetChange = (col) => {
    setTargetCol(col);
    loadAll(col);
  };

  const handleToggleDrop = (col) => {
    setPrepForm((prev) => ({
      ...prev,
      drop_columns: prev.drop_columns.includes(col)
        ? prev.drop_columns.filter((c) => c !== col)
        : [...prev.drop_columns, col],
    }));
  };

  const handlePreprocess = async (e) => {
    e.preventDefault();
    setPrepping(true);
    try {
      const newDs = await datasetsApi.preprocess(Number(datasetId), {
        ...prepForm,
        name: prepForm.name || null,
        target_column: targetCol || null,
      });
      addToast(`Created preprocessed dataset "${newDs.name}"`, 'success');
      navigate(`/datasets/${newDs.id}`);
    } catch (err) {
      addToast(extractError(err, 'Preprocessing failed'), 'error');
    } finally {
      setPrepping(false);
    }
  };

  if (loading && !dataset) {
    return <div className="text-slate-400 py-12 text-center">Analyzing dataset...</div>;
  }
  if (!dataset) {
    return <div className="text-rose-400 py-12 text-center">Dataset not found.</div>;
  }

  const activeProfile = explore?.column_profiles?.find((p) => p.column === selectedHistCol);
  const corrCols = Object.keys(explore?.correlation_matrix || {});

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link to="/datasets" className="text-xs text-slate-400 hover:text-white inline-flex items-center gap-1 mb-1">
            <ArrowLeft className="w-3.5 h-3.5" /> Back to Datasets
          </Link>
          <h1 className="text-2xl font-bold text-white">{dataset.name}</h1>
          <p className="text-sm text-slate-400">
            {dataset.row_count} rows · {dataset.column_count} columns · {dataset.missing_values_count} missing cells ·{' '}
            {explore?.duplicate_rows ?? 0} duplicates
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            className="input w-52"
            value={targetCol}
            onChange={(e) => handleTargetChange(e.target.value)}
          >
            <option value="">No target (Unsupervised)</option>
            {dataset.columns.map((c) => (
              <option key={c} value={c}>
                Target: {c}
              </option>
            ))}
          </select>
          <Link
            to={`/training?project=${dataset.project_id}&dataset=${dataset.id}&target=${encodeURIComponent(
              targetCol
            )}`}
            className="btn-primary"
          >
            <Cpu className="w-4 h-4" /> Train on Dataset
          </Link>
        </div>
      </div>

      {/* Automatic Task Detection Banner */}
      {taskDetect && (
        <div className="card p-4 border-indigo-500/30 bg-indigo-950/20 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <Sparkles className="w-5 h-5 text-indigo-400 mt-0.5 shrink-0" />
            <div>
              <p className="text-sm font-semibold text-white">
                Auto-Detected ML Task:{' '}
                <span className="text-indigo-300 uppercase">{taskDetect.detected_task_type}</span>{' '}
                <span className="text-xs font-normal text-slate-400">
                  ({Math.round(taskDetect.confidence * 100)}% confidence)
                </span>
              </p>
              <p className="text-xs text-slate-300 mt-0.5">{taskDetect.reasons?.join(' ')}</p>
            </div>
          </div>
        </div>
      )}

      {/* Tabs */}
      <div className="flex gap-2 border-b border-slate-800 pb-2">
        {[
          { id: 'explore', label: 'Data Exploration' },
          { id: 'preview', label: 'Row Preview' },
          { id: 'preprocess', label: 'Preprocessing Pipeline' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
              tab === t.id
                ? 'bg-indigo-600 text-white'
                : 'text-slate-400 hover:text-white hover:bg-slate-800'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'explore' && explore && (
        <div className="space-y-6">
          {/* Distribution Chart + Target Distribution */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="card p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="font-semibold text-white">Column Distribution</h2>
                <select
                  className="input w-48"
                  value={selectedHistCol}
                  onChange={(e) => setSelectedHistCol(e.target.value)}
                >
                  {explore.column_profiles.map((p) => (
                    <option key={p.column} value={p.column}>
                      {p.column} ({p.kind})
                    </option>
                  ))}
                </select>
              </div>
              {activeProfile?.histogram ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={activeProfile.histogram}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="bin" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Bar dataKey="count" fill="#6366f1" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : activeProfile?.top_values ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={activeProfile.top_values}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="value" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Bar dataKey="count" fill="#10b981" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="h-56 flex items-center justify-center text-sm text-slate-500">
                  No distribution available
                </div>
              )}
            </div>

            <div className="card p-4 space-y-3">
              <h2 className="font-semibold text-white">
                {targetCol ? `Target Distribution (${targetCol})` : 'Missing Values Summary'}
              </h2>
              {targetCol && explore.target_distribution ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={explore.target_distribution}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="label" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Bar dataKey="count" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : explore.missing_summary?.length > 0 ? (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={explore.missing_summary}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="column" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f8fafc' }}
                      />
                      <Bar dataKey="null_count" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="h-56 flex items-center justify-center text-sm text-emerald-400">
                  Zero missing values detected across all columns.
                </div>
              )}
            </div>
          </div>

          {/* Column Statistics Table */}
          <div className="card overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 font-semibold text-white">
              Column Statistical Profiles
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/70 text-slate-400 uppercase border-b border-slate-800">
                  <tr>
                    <th className="px-3 py-2.5">Column</th>
                    <th className="px-3 py-2.5">Kind</th>
                    <th className="px-3 py-2.5">Nulls</th>
                    <th className="px-3 py-2.5">Unique</th>
                    <th className="px-3 py-2.5">Mean / Top</th>
                    <th className="px-3 py-2.5">Std</th>
                    <th className="px-3 py-2.5">Min</th>
                    <th className="px-3 py-2.5">Median</th>
                    <th className="px-3 py-2.5">Max</th>
                    <th className="px-3 py-2.5">Outliers</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {explore.column_profiles.map((p) => (
                    <tr key={p.column}>
                      <td className="px-3 py-2 font-medium text-white">{p.column}</td>
                      <td className="px-3 py-2 text-slate-400">{p.kind}</td>
                      <td className="px-3 py-2 text-slate-300">
                        {p.null_count} ({p.null_pct}%)
                      </td>
                      <td className="px-3 py-2 text-slate-300">{p.unique_count}</td>
                      <td className="px-3 py-2 font-mono text-slate-300">
                        {p.mean !== undefined ? p.mean : p.top_values?.[0]?.value ?? '—'}
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-400">{p.std ?? '—'}</td>
                      <td className="px-3 py-2 font-mono text-slate-400">{p.min ?? '—'}</td>
                      <td className="px-3 py-2 font-mono text-slate-400">{p.median ?? '—'}</td>
                      <td className="px-3 py-2 font-mono text-slate-400">{p.max ?? '—'}</td>
                      <td className="px-3 py-2 text-slate-400">{p.outliers_iqr ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Correlation Matrix */}
          {corrCols.length >= 2 && (
            <div className="card overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-800 font-semibold text-white">
                Numeric Feature Correlation Matrix
              </div>
              <div className="overflow-x-auto p-3">
                <table className="w-full text-xs text-center border-collapse">
                  <thead>
                    <tr>
                      <th className="p-2 text-left text-slate-400">Feature</th>
                      {corrCols.map((c) => (
                        <th key={c} className="p-2 text-slate-400 font-medium">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {corrCols.map((r) => (
                      <tr key={r}>
                        <td className="p-2 text-left font-medium text-slate-200">{r}</td>
                        {corrCols.map((c) => {
                          const v = explore.correlation_matrix[r][c];
                          const abs = Math.abs(v);
                          const bg =
                            v >= 0
                              ? `rgba(99, 102, 241, ${abs * 0.55})`
                              : `rgba(244, 63, 94, ${abs * 0.55})`;
                          return (
                            <td
                              key={c}
                              style={{ backgroundColor: bg }}
                              className="p-2 font-mono text-slate-100 border border-slate-900"
                            >
                              {v.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {tab === 'preview' && preview && (
        <div className="card overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-800 text-sm font-semibold text-white">
            First {preview.rows.length} of {preview.total_rows} rows
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/70 text-slate-400 border-b border-slate-800">
                <tr>
                  {preview.columns.map((c) => (
                    <th key={c} className="px-3 py-2.5 whitespace-nowrap">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {preview.rows.map((row, idx) => (
                  <tr key={idx}>
                    {preview.columns.map((c) => (
                      <td key={c} className="px-3 py-2 text-slate-200 whitespace-nowrap">
                        {row[c] === null || row[c] === undefined ? (
                          <span className="text-amber-400 italic">null</span>
                        ) : (
                          String(row[c])
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === 'preprocess' && (
        <form onSubmit={handlePreprocess} className="card p-5 space-y-5">
          <div className="flex items-center gap-2">
            <Sliders className="w-5 h-5 text-indigo-400" />
            <h2 className="font-semibold text-white">Build Preprocessed Dataset Version</h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Output Dataset Name</label>
              <input
                className="input"
                value={prepForm.name}
                onChange={(e) => setPrepForm({ ...prepForm, name: e.target.value })}
                placeholder={`${dataset.name} (Preprocessed)`}
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Missing Value Strategy</label>
              <select
                className="input"
                value={prepForm.missing_strategy}
                onChange={(e) => setPrepForm({ ...prepForm, missing_strategy: e.target.value })}
              >
                <option value="median">Median (numeric) / Mode (cat)</option>
                <option value="mean">Mean (numeric) / Mode (cat)</option>
                <option value="drop_rows">Drop rows with nulls</option>
                <option value="constant">Constant fill (0 / missing)</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Categorical Encoding</label>
              <select
                className="input"
                value={prepForm.categorical_encoding}
                onChange={(e) => setPrepForm({ ...prepForm, categorical_encoding: e.target.value })}
              >
                <option value="label_encode">Label Encoding</option>
                <option value="one_hot">One-Hot Encoding</option>
                <option value="none">None (numeric coercion)</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Feature Scaling</label>
              <select
                className="input"
                value={prepForm.scaling}
                onChange={(e) => setPrepForm({ ...prepForm, scaling: e.target.value })}
              >
                <option value="standard">StandardScaler (z-score)</option>
                <option value="minmax">MinMaxScaler [0, 1]</option>
                <option value="robust">RobustScaler (median/IQR)</option>
                <option value="none">No Scaling</option>
              </select>
            </div>
            <div className="flex items-center gap-4 pt-5">
              <label className="inline-flex items-center gap-2 text-sm text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={prepForm.remove_duplicates}
                  onChange={(e) => setPrepForm({ ...prepForm, remove_duplicates: e.target.checked })}
                />
                Remove Duplicates
              </label>
              <label className="inline-flex items-center gap-2 text-sm text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={prepForm.clip_outliers}
                  onChange={(e) => setPrepForm({ ...prepForm, clip_outliers: e.target.checked })}
                />
                Clip IQR Outliers
              </label>
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-2">Drop Columns (optional)</label>
            <div className="flex flex-wrap gap-2">
              {dataset.columns
                .filter((c) => c !== targetCol)
                .map((col) => {
                  const dropped = prepForm.drop_columns.includes(col);
                  return (
                    <button
                      type="button"
                      key={col}
                      onClick={() => handleToggleDrop(col)}
                      className={`px-3 py-1 rounded-lg text-xs border transition-colors ${
                        dropped
                          ? 'bg-rose-600/20 border-rose-500/40 text-rose-300 line-through'
                          : 'bg-slate-800 border-slate-700 text-slate-300 hover:border-slate-500'
                      }`}
                    >
                      {col}
                    </button>
                  );
                })}
            </div>
          </div>

          <div className="flex justify-end">
            <button type="submit" disabled={prepping} className="btn-primary">
              {prepping ? 'Running Pipeline...' : 'Save Preprocessed Dataset'}
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
