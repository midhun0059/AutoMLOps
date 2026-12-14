import React from 'react';

const STYLE_MAP = {
  active: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  completed: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  promoted: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  success: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  healthy: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  Production: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  Staging: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  warning: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  paused: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  pending_approval: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  running: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30',
  pending: 'bg-slate-500/15 text-slate-300 border-slate-500/30',
  None: 'bg-slate-500/15 text-slate-300 border-slate-500/30',
  Archived: 'bg-slate-600/20 text-slate-400 border-slate-600/40',
  archived: 'bg-slate-600/20 text-slate-400 border-slate-600/40',
  stopped: 'bg-slate-600/20 text-slate-400 border-slate-600/40',
  failed: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  error: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  critical: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  rejected: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
};

export default function StatusBadge({ status }) {
  const cls = STYLE_MAP[status] || 'bg-slate-700/40 text-slate-300 border-slate-600/40';
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium border ${cls}`}>
      {status}
    </span>
  );
}
