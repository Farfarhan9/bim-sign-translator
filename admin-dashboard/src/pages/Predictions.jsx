import { useEffect, useState } from "react";
import { api } from "../api";

export default function Predictions() {
  const [rows, setRows] = useState([]);
  useEffect(() => { api.get("/admin/predictions?limit=300").then(setRows); }, []);

  // CSV export -> paste into Excel for the response-time analysis in Chapter 5
  const csv = () => {
    const head = "id,created_at,uid,label,confidence,status,landmark_ms,model_ms,total_ms\n";
    const body = rows.map((r) => [r.id, r.created_at, r.uid ?? "", r.label ?? "", r.confidence, r.status,
      r.landmark_ms, r.model_ms, r.total_ms].join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([head + body], { type: "text/csv" }));
    a.download = "recognition_logs.csv";
    a.click();
  };

  return (
    <>
      <div className="row between">
        <h1>Recognition Logs</h1>
        <button className="ghost" onClick={csv}>Export CSV</button>
      </div>
      <table>
        <thead><tr><th>#</th><th>Time</th><th>Result</th><th>Confidence</th><th>Status</th><th>Landmarks</th><th>Model</th><th>Total</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <td>{r.id}</td>
              <td>{new Date(r.created_at).toLocaleString()}</td>
              <td><code>{r.label ?? "—"}</code></td>
              <td>{r.confidence != null ? `${(r.confidence * 100).toFixed(1)}%` : "—"}</td>
              <td><span className={`pill ${r.status}`}>{r.status}</span></td>
              <td>{r.landmark_ms?.toFixed(0)} ms</td>
              <td>{r.model_ms?.toFixed(0)} ms</td>
              <td><b>{r.total_ms?.toFixed(0)} ms</b></td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
