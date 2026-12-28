const API_BASE = import.meta.env.VITE_API_URL || '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await res.json() : await res.text();
  if (!res.ok) {
    const msg = typeof data === 'object' && data?.error ? data.error : `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

export const api = {
  getHealth: () => request('/health'),
  getOverview: () => request('/overview'),
  getSettings: () => request('/settings'),
  updateSettings: (payload) =>
    request('/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getModels: () => request('/models'),
  selectModel: (preference) =>
    request('/models/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preference }),
    }),
  uploadCustomModel: (file) => {
    const form = new FormData();
    form.append('file', file);
    return request('/models/upload', { method: 'POST', body: form });
  },

  startWebcam: (webcamIndex) =>
    request('/webcam/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(webcamIndex !== undefined ? { webcam_index: webcamIndex } : {}),
    }),
  pauseWebcam: () => request('/webcam/pause', { method: 'POST' }),
  resumeWebcam: () => request('/webcam/resume', { method: 'POST' }),
  stopWebcam: () => request('/webcam/stop', { method: 'POST' }),
  getWebcamStatus: () => request('/webcam/status'),
  captureScreenshot: () => request('/webcam/screenshot', { method: 'POST' }),
  webcamFeedUrl: () => `${API_BASE}/webcam/feed`,

  detectImage: (file, conf, iou) => {
    const form = new FormData();
    form.append('image', file);
    if (conf !== undefined) form.append('conf', conf);
    if (iou !== undefined) form.append('iou', iou);
    return request('/detect/image', { method: 'POST', body: form });
  },

  uploadVideo: (file, conf, iou, countingLine) => {
    const form = new FormData();
    form.append('video', file);
    if (conf !== undefined) form.append('conf', conf);
    if (iou !== undefined) form.append('iou', iou);
    if (countingLine) form.append('counting_line', JSON.stringify(countingLine));
    return request('/videos/upload', { method: 'POST', body: form });
  },
  getVideos: () => request('/videos'),
  getVideoStatus: (id) => request(`/videos/${id}`),
  processedVideoUrl: (filename) => `${API_BASE}/videos/file/${encodeURIComponent(filename)}`,
  reportDownloadUrl: (filename) => `${API_BASE}/reports/${encodeURIComponent(filename)}`,

  getSessions: (limit = 50) => request(`/sessions?limit=${limit}`),
  getSessionDetail: (id) => request(`/sessions/${id}`),
  sessionCsvUrl: (id) => `${API_BASE}/sessions/${id}/export`,

  getDatasetStats: () => request('/dataset/stats'),
  datasetSampleUrl: (filename) => `${API_BASE}/dataset/samples/${encodeURIComponent(filename)}`,

  getTrainingRuns: () => request('/training/runs'),
  startTraining: (payload) =>
    request('/training/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getEvaluations: () => request('/evaluation/results'),
  runEvaluation: (payload) =>
    request('/evaluation/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload || {}),
    }),
  evalPlotUrl: (path) => `${API_BASE}/evaluation/plots/${path}`,

  getAnalytics: () => request('/analytics'),
};
