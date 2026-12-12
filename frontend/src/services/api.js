import axios from "axios";

const TOKEN_KEY = "forensix_token";
export const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || "" });

export const getToken = () => localStorage.getItem(TOKEN_KEY);
export const setToken = (t) => (t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY));

api.interceptors.request.use((cfg) => {
  const t = getToken();
  if (t) cfg.headers.Authorization = `Bearer ${t}`;
  return cfg;
});

let onUnauthorized = () => {};
export const setUnauthorizedHandler = (fn) => (onUnauthorized = fn);
api.interceptors.response.use(
  (r) => r,
  (e) => {
    if (e.response?.status === 401 && !e.config.url.includes("/auth/login")) onUnauthorized();
    return Promise.reject(e);
  }
);

/** Turn an axios error into a readable message. */
export function errorMessage(e) {
  const d = e.response?.data?.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map((x) => x.msg?.replace("Value error, ", "")).join(". ");
  if (e.code === "ERR_NETWORK") return "Cannot reach the server. Check that the backend is running.";
  return e.message || "Something went wrong.";
}

export const authApi = {
  register: (b) => api.post("/api/auth/register", b).then((r) => r.data),
  login: (b) => api.post("/api/auth/login", b).then((r) => r.data),
  me: () => api.get("/api/auth/me").then((r) => r.data),
};
export const analysisApi = {
  analyze: (file, onProgress) => {
    const fd = new FormData();
    fd.append("file", file);
    return api.post("/api/analyze", fd, { onUploadProgress: (p) => onProgress?.(p.total ? p.loaded / p.total : 0) }).then((r) => r.data);
  },
  history: (params) => api.get("/api/history", { params }).then((r) => r.data),
  get: (id) => api.get(`/api/history/${id}`).then((r) => r.data),
  remove: (id) => api.delete(`/api/history/${id}`),
  file: (id, kind) => api.get(`/api/history/${id}/files/${kind}`, { responseType: "blob" }).then((r) => URL.createObjectURL(r.data)),
};
export const dashApi = {
  stats: () => api.get("/api/dashboard/stats").then((r) => r.data),
  metrics: () => api.get("/api/model/metrics").then((r) => r.data),
  health: () => api.get("/api/health").then((r) => r.data),
};
export const reportApi = {
  list: () => api.get("/api/reports").then((r) => r.data),
  create: (analysis_id) => api.post("/api/reports", { analysis_id }).then((r) => r.data),
  download: async (id) => {
    const r = await api.get(`/api/reports/${id}`, { responseType: "blob" });
    const url = URL.createObjectURL(r.data);
    const a = document.createElement("a");
    a.href = url; a.download = `forensix-report-${id}.pdf`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  },
};
