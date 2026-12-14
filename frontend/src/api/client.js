import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api';

export const apiClient = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem('automlops_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401 && !err.config?.url?.includes('/auth/login')) {
      localStorage.removeItem('automlops_token');
      localStorage.removeItem('automlops_user');
      if (window.location.pathname !== '/login' && window.location.pathname !== '/register') {
        window.location.href = '/login';
      }
    }
    return Promise.reject(err);
  }
);

export const extractError = (err, fallback = 'Request failed') =>
  err?.response?.data?.detail || err?.message || fallback;

export const authApi = {
  register: (data) => apiClient.post('/auth/register', data).then((r) => r.data),
  login: (data) => apiClient.post('/auth/login', data).then((r) => r.data),
  me: () => apiClient.get('/auth/me').then((r) => r.data),
  changePassword: (data) => apiClient.post('/auth/change-password', data).then((r) => r.data),
  logout: () => apiClient.post('/auth/logout').then((r) => r.data),
};

export const dashboardApi = {
  health: () => apiClient.get('/health').then((r) => r.data),
  summary: () => apiClient.get('/dashboard/summary').then((r) => r.data),
};

export const projectsApi = {
  list: (params) => apiClient.get('/projects', { params }).then((r) => r.data),
  create: (data) => apiClient.post('/projects', data).then((r) => r.data),
  get: (id) => apiClient.get(`/projects/${id}`).then((r) => r.data),
  update: (id, data) => apiClient.patch(`/projects/${id}`, data).then((r) => r.data),
  remove: (id) => apiClient.delete(`/projects/${id}`).then((r) => r.data),
};

export const datasetsApi = {
  list: (params) => apiClient.get('/datasets', { params }).then((r) => r.data),
  get: (id) => apiClient.get(`/datasets/${id}`).then((r) => r.data),
  upload: (formData) =>
    apiClient.post('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    }).then((r) => r.data),
  createSample: (data) => apiClient.post('/datasets/sample', data).then((r) => r.data),
  preview: (id, params) => apiClient.get(`/datasets/${id}/preview`, { params }).then((r) => r.data),
  explore: (id, params) => apiClient.get(`/datasets/${id}/explore`, { params }).then((r) => r.data),
  preprocess: (id, data) => apiClient.post(`/datasets/${id}/preprocess`, data).then((r) => r.data),
  remove: (id) => apiClient.delete(`/datasets/${id}`).then((r) => r.data),
};

export const mlApi = {
  algorithms: () => apiClient.get('/ml/algorithms').then((r) => r.data),
  detectTask: (data) => apiClient.post('/ml/detect-task', data).then((r) => r.data),
  recommend: (data) => apiClient.post('/ml/recommend', data).then((r) => r.data),
  train: (data) => apiClient.post('/ml/train', data).then((r) => r.data),
  trainBatch: (data) => apiClient.post('/ml/train-batch', data).then((r) => r.data),
};

export const experimentsApi = {
  list: (params) => apiClient.get('/experiments', { params }).then((r) => r.data),
  get: (id) => apiClient.get(`/experiments/${id}`).then((r) => r.data),
  compare: (experimentIds) =>
    apiClient.post('/experiments/compare', { experiment_ids: experimentIds }).then((r) => r.data),
  rerun: (id) => apiClient.post(`/experiments/${id}/rerun`).then((r) => r.data),
  remove: (id) => apiClient.delete(`/experiments/${id}`).then((r) => r.data),
};

export const registryApi = {
  listModels: (params) => apiClient.get('/registry/models', { params }).then((r) => r.data),
  getModel: (id) => apiClient.get(`/registry/models/${id}`).then((r) => r.data),
  registerModel: (data) => apiClient.post('/registry/models', data).then((r) => r.data),
  deleteModel: (id) => apiClient.delete(`/registry/models/${id}`).then((r) => r.data),
  transitionStage: (versionId, data) =>
    apiClient.post(`/registry/versions/${versionId}/stage`, data).then((r) => r.data),
};

export const deploymentsApi = {
  list: (params) => apiClient.get('/deployments', { params }).then((r) => r.data),
  get: (id) => apiClient.get(`/deployments/${id}`).then((r) => r.data),
  create: (data) => apiClient.post('/deployments', data).then((r) => r.data),
  update: (id, data) => apiClient.patch(`/deployments/${id}`, data).then((r) => r.data),
  remove: (id) => apiClient.delete(`/deployments/${id}`).then((r) => r.data),
  predict: (id, features) =>
    apiClient.post(`/deployments/${id}/predict`, { features }).then((r) => r.data),
  predictBatch: (id, records) =>
    apiClient.post(`/deployments/${id}/predict-batch`, { records }).then((r) => r.data),
  monitoring: (id, params) =>
    apiClient.get(`/deployments/${id}/monitoring`, { params }).then((r) => r.data),
  logs: (id, params) => apiClient.get(`/deployments/${id}/logs`, { params }).then((r) => r.data),
};

export const retrainingApi = {
  listPolicies: (params) => apiClient.get('/retraining/policies', { params }).then((r) => r.data),
  createPolicy: (data) => apiClient.post('/retraining/policies', data).then((r) => r.data),
  updatePolicy: (id, data) => apiClient.patch(`/retraining/policies/${id}`, data).then((r) => r.data),
  deletePolicy: (id) => apiClient.delete(`/retraining/policies/${id}`).then((r) => r.data),
  evaluate: () => apiClient.post('/retraining/evaluate').then((r) => r.data),
  listJobs: (params) => apiClient.get('/retraining/jobs', { params }).then((r) => r.data),
  trigger: (data) => apiClient.post('/retraining/trigger', data).then((r) => r.data),
  approveJob: (id, data) => apiClient.post(`/retraining/jobs/${id}/approve`, data).then((r) => r.data),
  promoteJob: (id) => apiClient.post(`/retraining/jobs/${id}/promote`).then((r) => r.data),
  rejectJob: (id, data) => apiClient.post(`/retraining/jobs/${id}/reject`, data).then((r) => r.data),
};
