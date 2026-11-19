import { useEffect, useState } from "react";
import { api } from "../api";

export default function Feedback() {
  const [rows, setRows] = useState([]);
  const [status, setStatus] = useState("open");
  const [clip, setClip] = useState(null);

  const load = () => api.get(`/admin/feedback${status ? `?status=${status}` : ""}`).then(setRows);
  useEffect(() => { load(); }, [status]);

  const set = async (f, st) => { await api.patch(`/admin/feedback/${f.id}`, { status: st }); load(); };
  const addToDataset = async (f) => {
    try { await api.post(`/admin/feedback/${f.id}/add-to-dataset`); load(); }
    catch (e) { alert(e.message); }
  };
  const play = async (f) => setClip(await api.blob(`/admin/feedback/${f.id}/clip`));

  return (
    <>
      <h1>Recognition Error Reports</h1>
      <p><small>Users report wrong translations from the app. If they allowed clip sharing, you can watch the clip
        and add it (with the correct label) to the dataset for the next retraining.</small></p>
      <select value={status} onChange={(e) => setStatus(e.target.value)}>
        <option value="open">Open</option>
        <option value="reviewed">Reviewed</option>
        <option value="added_to_dataset">Added to dataset</option>
        <option value="dismissed">Dismissed</option>
        <option value="">All</option>
      </select>
      {clip && <video src={clip} controls autoPlay className="preview" />}
      <table>
        <thead><tr><th>Date</th><th>Predicted</th><th>Correct</th><th>Comment</th><th>Clip</th><th>Status</th><th></th></tr></thead>
        <tbody>
          {rows.map((f) => (
            <tr key={f.id}>
              <td>{new Date(f.created_at).toLocaleString()}</td>
              <td><code>{f.predicted_label}</code></td>
              <td><code>{f.correct_label || "—"}</code></td>
              <td>{f.comment}</td>
              <td>{f.has_clip ? <button className="link" onClick={() => play(f)}>▶ play</button> : "—"}</td>
              <td><span className={`pill ${f.status}`}>{f.status}</span></td>
              <td className="actions">
                {f.has_clip && f.correct_label && f.status !== "added_to_dataset" && (
                  <button onClick={() => addToDataset(f)}>Add to dataset</button>
                )}
                <button className="ghost" onClick={() => set(f, "reviewed")}>Reviewed</button>
                <button className="ghost" onClick={() => set(f, "dismissed")}>Dismiss</button>
              </td>
            </tr>
          ))}
          {!rows.length && <tr><td colSpan={7}>Nothing here.</td></tr>}
        </tbody>
      </table>
    </>
  );
}
