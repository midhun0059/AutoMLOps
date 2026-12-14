import React from 'react';
import { ChevronLeft, ChevronRight, Search } from 'lucide-react';

export default function DataTable({
  columns,
  rows,
  total = 0,
  page = 1,
  pageSize = 20,
  onPageChange,
  search,
  onSearchChange,
  searchPlaceholder = 'Search...',
  emptyText = 'No records found.',
  loading = false,
}) {
  const totalPages = Math.max(1, Math.ceil((total || rows.length) / pageSize));

  return (
    <div className="space-y-3">
      {onSearchChange && (
        <div className="relative max-w-xs">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            className="input pl-9"
            value={search || ''}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder={searchPlaceholder}
          />
        </div>
      )}

      <div className="card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-950/70 border-b border-slate-800 text-xs uppercase text-slate-400">
              <tr>
                {columns.map((c) => (
                  <th key={c.key} className="px-4 py-3 font-medium whitespace-nowrap">
                    {c.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {loading ? (
                <tr>
                  <td colSpan={columns.length} className="px-4 py-8 text-center text-slate-400">
                    Loading...
                  </td>
                </tr>
              ) : rows.length === 0 ? (
                <tr>
                  <td colSpan={columns.length} className="px-4 py-8 text-center text-slate-400">
                    {emptyText}
                  </td>
                </tr>
              ) : (
                rows.map((row, idx) => (
                  <tr key={row.id ?? idx} className="hover:bg-slate-800/35 transition-colors">
                    {columns.map((c) => (
                      <td key={c.key} className="px-4 py-3 text-slate-200 align-middle">
                        {c.render ? c.render(row) : row[c.key]}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {onPageChange && total > pageSize && (
          <div className="flex items-center justify-between px-4 py-2.5 border-t border-slate-800 text-xs text-slate-400">
            <span>
              Page {page} of {totalPages} ({total} total)
            </span>
            <div className="flex items-center gap-1.5">
              <button
                className="btn-secondary px-2 py-1 text-xs"
                disabled={page <= 1}
                onClick={() => onPageChange(page - 1)}
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button
                className="btn-secondary px-2 py-1 text-xs"
                disabled={page >= totalPages}
                onClick={() => onPageChange(page + 1)}
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
