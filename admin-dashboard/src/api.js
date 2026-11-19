import { auth } from "./firebase";

export const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000/api";

async function headers(json = true) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  const u = auth?.currentUser;
  if (u) h["Authorization"] = `Bearer ${await u.getIdToken()}`;
  return h;
}

async function handle(res) {
  if (res.status === 204) return null;
  const ct = res.headers.get("content-type") || "";
  const body = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) throw new Error(body?.error || `HTTP ${res.status}`);
  return body;
}

export const api = {
  get: async (p) => handle(await fetch(API_URL + p, { headers: await headers() })),
  post: async (p, data) =>
    handle(await fetch(API_URL + p, { method: "POST", headers: await headers(), body: JSON.stringify(data ?? {}) })),
  put: async (p, data) =>
    handle(await fetch(API_URL + p, { method: "PUT", headers: await headers(), body: JSON.stringify(data) })),
  patch: async (p, data) =>
    handle(await fetch(API_URL + p, { method: "PATCH", headers: await headers(), body: JSON.stringify(data) })),
  del: async (p) => handle(await fetch(API_URL + p, { method: "DELETE", headers: await headers() })),
  upload: async (p, formData) =>
    handle(await fetch(API_URL + p, { method: "POST", headers: await headers(false), body: formData })),
  // downloads / media need the token too, so fetch as blob and open
  blob: async (p) => {
    const res = await fetch(API_URL + p, { headers: await headers(false) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return URL.createObjectURL(await res.blob());
  },
};
