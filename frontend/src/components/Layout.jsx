import React, { useState } from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import {
  Activity,
  Cpu,
  Database,
  FlaskConical,
  FolderKanban,
  KeyRound,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  RefreshCw,
  Rocket,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../context/ToastContext';
import { authApi, extractError } from '../api/client';
import Modal from './Modal';

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/projects', label: 'Projects', icon: FolderKanban },
  { to: '/datasets', label: 'Datasets & Prep', icon: Database },
  { to: '/training', label: 'ML Training Studio', icon: Cpu },
  { to: '/experiments', label: 'Experiments & Compare', icon: FlaskConical },
  { to: '/registry', label: 'Model Registry', icon: Layers },
  { to: '/deployments', label: 'Deployments & Predict', icon: Rocket },
  { to: '/monitoring', label: 'Monitoring & Drift', icon: Activity },
  { to: '/retraining', label: 'Auto Retraining', icon: RefreshCw },
];

export default function Layout() {
  const { user, logout } = useAuth();
  const { addToast } = useToast();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [pwModal, setPwModal] = useState(false);
  const [pwForm, setPwForm] = useState({ current_password: '', new_password: '' });

  const handleLogout = async () => {
    await logout();
    navigate('/login');
  };

  const handleChangePassword = async (e) => {
    e.preventDefault();
    try {
      await authApi.changePassword(pwForm);
      addToast('Password updated successfully', 'success');
      setPwModal(false);
      setPwForm({ current_password: '', new_password: '' });
    } catch (err) {
      addToast(extractError(err, 'Failed to update password'), 'error');
    }
  };

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-64 bg-slate-900 border-r border-slate-800 flex flex-col transform transition-transform duration-200 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        <div className="h-16 px-5 flex items-center justify-between border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center font-bold text-white shadow">
              A
            </div>
            <div>
              <span className="font-bold text-white tracking-tight">AutoMLOps</span>
              <p className="text-[10px] text-slate-400 uppercase tracking-widest">ML Lifecycle</p>
            </div>
          </div>
          <button
            className="lg:hidden text-slate-400 hover:text-white"
            onClick={() => setSidebarOpen(false)}
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                    isActive
                      ? 'bg-indigo-600/20 text-indigo-300 border border-indigo-500/30'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60'
                  }`
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="p-3 border-t border-slate-800 space-y-2">
          <div className="px-3 py-2 rounded-lg bg-slate-950/80 border border-slate-800">
            <p className="text-xs font-semibold text-white truncate">{user?.full_name || user?.username}</p>
            <p className="text-[11px] text-slate-400 truncate">{user?.email}</p>
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => setPwModal(true)}
              className="btn-secondary flex-1 text-xs py-1.5 px-2"
              title="Change Password"
            >
              <KeyRound className="w-3.5 h-3.5" />
              Password
            </button>
            <button
              onClick={handleLogout}
              className="btn-danger flex-1 text-xs py-1.5 px-2"
              title="Logout"
            >
              <LogOut className="w-3.5 h-3.5" />
              Logout
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-slate-800 bg-slate-900/50 backdrop-blur px-4 lg:px-6 flex items-center justify-between">
          <button
            className="lg:hidden text-slate-300 hover:text-white p-1.5"
            onClick={() => setSidebarOpen(true)}
          >
            <Menu className="w-5 h-5" />
          </button>
          <div className="hidden sm:flex items-center gap-2 text-xs text-slate-400">
            <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
            <span>Isolated Multi-User Workspace · Authenticated Session</span>
          </div>
          <div className="text-xs text-slate-400">
            Signed in as <span className="text-slate-200 font-medium">{user?.username}</span>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 overflow-y-auto">
          <Outlet />
        </main>
      </div>

      <Modal open={pwModal} onClose={() => setPwModal(false)} title="Change Password">
        <form onSubmit={handleChangePassword} className="space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Current Password</label>
            <input
              type="password"
              required
              className="input"
              value={pwForm.current_password}
              onChange={(e) => setPwForm({ ...pwForm, current_password: e.target.value })}
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">New Password (min 6 chars)</label>
            <input
              type="password"
              required
              minLength={6}
              className="input"
              value={pwForm.new_password}
              onChange={(e) => setPwForm({ ...pwForm, new_password: e.target.value })}
            />
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-secondary" onClick={() => setPwModal(false)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary">
              Update Password
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
