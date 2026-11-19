import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";

const Stat = ({ label, value, sub }) => (
  <div className="card stat">
    <span>{label}</span>
    <strong>{value}</strong>
    {sub && <small>{sub}</small>}
  </div>
);

export default function Dashboard() {
  const [s, setS] = useState(null);
  const [model, setModel] = useState(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    api.get("/admin/stats").then(setS).catch((e) => setErr(e.message));
    api.get("/admin/model").then(setModel).catch(() => {});
  }, []);

  if (err) return <p className="error">{err} — is the Flask server running?</p>;
  if (!s) return <p>Loading…</p>;

  const m = model?.versions?.[0]?.metrics;
  return (
    <>
      <h1>System Analytics</h1>
      <div className="grid4">
        <Stat label="Registered users" value={s.total_users} />
        <Stat label="Recognitions" value={s.total_predictions}
              sub={`${s.predictions_by_status.ok || 0} confident · ${s.predictions_by_status.uncertain || 0} uncertain`} />
        <Stat label="Avg response time" value={`${(s.avg_total_ms / 1000).toFixed(2)} s`}
              sub={`landmarks ${s.avg_landmark_ms} ms · model ${s.avg_model_ms} ms`} />
        <Stat label="Open feedback" value={s.open_feedback} sub={`${s.active_signs} active signs`} />
      </div>

      <div className="grid2">
        <div className="card">
          <h3>Recognitions – last 14 days</h3>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={s.predictions_per_day}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis dataKey="date" tickFormatter={(d) => d.slice(5)} fontSize={12} />
              <YAxis allowDecimals={false} fontSize={12} />
              <Tooltip />
              <Line type="monotone" dataKey="count" stroke="#2563eb" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div className="card">
          <h3>Most recognised signs</h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={s.top_signs} layout="vertical" margin={{ left: 40 }}>
              <XAxis type="number" allowDecimals={false} fontSize={12} />
              <YAxis type="category" dataKey="label" width={110} fontSize={12} />
              <Tooltip />
              <Bar dataKey="count" fill="#2563eb" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card">
        <h3>Recognition model</h3>
        {model?.loaded ? (
          <p>
            <b>{model.meta.arch}</b> · {model.meta.classes.length} classes · trained with TF {model.meta.tf_version} ·
            test accuracy <b>{((model.meta.test_accuracy ?? 0) * 100).toFixed(1)}%</b>
            {m && <> · F1 (macro) <b>{(m.f1_macro * 100).toFixed(1)}%</b> · precision {(m.precision_macro * 100).toFixed(1)}% · recall {(m.recall_macro * 100).toFixed(1)}%</>}
          </p>
        ) : (
          <p className="error">Model not loaded: {model?.error}</p>
        )}
      </div>
    </>
  );
}
