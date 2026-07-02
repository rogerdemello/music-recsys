// Thin API client. In dev, Vite proxies /api -> FastAPI; in prod set VITE base.
const BASE = import.meta.env.VITE_RECSYS_API || "/api";

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} -> ${res.status}`);
  return res.json();
}

export const recommend = (user_id, k, exclude_seen) =>
  post("/recommend", { user_id, k, exclude_seen });
export const similar = (item_id, k) => post("/similar", { item_id, k });
export const explain = (user_id, k) => post("/explain", { user_id, k });
export const sendFeedback = (user_id, item_id, event_type) =>
  post("/feedback", { user_id, item_id, event_type });
export const health = () => fetch(`${BASE}/health`).then((r) => r.json());
