import { useEffect, useState } from "react";
import { recommend, similar, explain, sendFeedback, health } from "./api.js";

const card = {
  border: "1px solid #333",
  borderRadius: 8,
  padding: "10px 14px",
  marginBottom: 8,
  display: "flex",
  justifyContent: "space-between",
  alignItems: "center",
};

export default function App() {
  const [userId, setUserId] = useState("user_0");
  const [k, setK] = useState(20);
  const [resp, setResp] = useState(null);
  const [reasons, setReasons] = useState({});
  const [status, setStatus] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    health().then(setStatus).catch(() => setStatus(null));
  }, []);

  async function onRecommend() {
    setErr(null);
    try {
      const r = await recommend(userId, Number(k), true);
      setResp(r);
      const ex = await explain(userId, Number(k));
      const map = {};
      (ex.explanations || []).forEach((e) => {
        map[e.item_id] = (e.because_you_listened_to || []).map((d) => d.item_id);
      });
      setReasons(map);
    } catch (e) {
      setErr(String(e));
    }
  }

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", maxWidth: 820, margin: "40px auto", color: "#eee", background: "#111", padding: 24, borderRadius: 12 }}>
      <h1>🎵 Music Recommendation System</h1>
      <p style={{ opacity: 0.7 }}>
        {status ? `backend: ${status.status} · model: ${status.models_loaded}` : "API unreachable"}
      </p>

      <div style={{ display: "flex", gap: 8, alignItems: "center", margin: "16px 0" }}>
        <input value={userId} onChange={(e) => setUserId(e.target.value)}
               style={{ padding: 8, flex: 1 }} placeholder="user id" />
        <input type="number" value={k} min={5} max={50} onChange={(e) => setK(e.target.value)}
               style={{ padding: 8, width: 80 }} />
        <button onClick={onRecommend} style={{ padding: "8px 16px" }}>Recommend</button>
      </div>

      {err && <p style={{ color: "salmon" }}>{err}</p>}

      {resp && (
        <>
          <div style={{ display: "flex", gap: 16, opacity: 0.8, marginBottom: 12 }}>
            <span>model: {resp.model_version}</span>
            <span>variant: {resp.variant}</span>
            <span>{resp.latency_ms} ms</span>
            <span>{resp.served_from}</span>
          </div>
          {resp.items.map((it, i) => (
            <div key={it.item_id} style={card}>
              <div>
                <strong>#{i + 1} {it.item_id}</strong>
                <div style={{ fontSize: 12, opacity: 0.6 }}>
                  score {it.score.toFixed(4)}
                  {reasons[it.item_id]?.length ? ` · because you played ${reasons[it.item_id].join(", ")}` : ""}
                </div>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button onClick={() => sendFeedback(userId, it.item_id, "like")}>👍</button>
                <button onClick={async () => alert(JSON.stringify((await similar(it.item_id, 5)).items, null, 2))}>
                  similar
                </button>
              </div>
            </div>
          ))}
        </>
      )}
    </div>
  );
}
