import { useEffect, useState } from "react";
import { api } from "../api";

const EMPTY = { label: "", text_ms: "", text_en: "", category: "medical", description: "", sign_type: "isolated" };

export default function Signs() {
  const [signs, setSigns] = useState([]);
  const [q, setQ] = useState("");
  const [edit, setEdit] = useState(null);     // sign being edited / created
  const [videosOf, setVideosOf] = useState(null);
  const [err, setErr] = useState("");

  const load = () => api.get("/admin/signs").then(setSigns).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, []);

  const save = async () => {
    try {
      if (edit.id) await api.put(`/admin/signs/${edit.id}`, edit);
      else await api.post("/admin/signs", edit);
      setEdit(null);
      load();
    } catch (e) { alert(e.message); }
  };

  const toggle = async (s) => { await api.put(`/admin/signs/${s.id}`, { is_active: !s.is_active }); load(); };

  const remove = async (s) => {
    if (!window.confirm(`Delete "${s.label}" and its uploaded videos?`)) return;
    await api.del(`/admin/signs/${s.id}`);
    load();
  };

  const exportZip = async () => {
    const url = await api.blob("/admin/dataset/export");
    const a = document.createElement("a");
    a.href = url;
    a.download = "bim_extra_videos.zip";
    a.click();
  };

  const shown = signs.filter((s) => (s.label + s.text_ms + s.text_en).toLowerCase().includes(q.toLowerCase()));

  return (
    <>
      <div className="row between">
        <h1>BIM Dataset Management</h1>
        <div className="row">
          <button className="ghost" onClick={exportZip}>Export approved videos (.zip)</button>
          <button onClick={() => setEdit({ ...EMPTY })}>+ New sign</button>
        </div>
      </div>
      {err && <p className="error">{err}</p>}
      <input placeholder="Search…" value={q} onChange={(e) => setQ(e.target.value)} />
      <table>
        <thead>
          <tr><th>Label (class)</th><th>Malay text</th><th>English text</th><th>Type</th><th>Extra videos</th><th>Active</th><th></th></tr>
        </thead>
        <tbody>
          {shown.map((s) => (
            <tr key={s.id} className={s.is_active ? "" : "muted"}>
              <td><code>{s.label}</code></td>
              <td>{s.text_ms}</td>
              <td>{s.text_en}</td>
              <td>{s.sign_type}</td>
              <td><button className="link" onClick={() => setVideosOf(s)}>{s.approved_videos}/{s.video_count}</button></td>
              <td><input type="checkbox" checked={s.is_active} onChange={() => toggle(s)} /></td>
              <td className="actions">
                <button className="ghost" onClick={() => setEdit({ ...s })}>Edit</button>
                <button className="danger" onClick={() => remove(s)}>Delete</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {edit && (
        <div className="modal" onClick={() => setEdit(null)}>
          <div className="card" onClick={(e) => e.stopPropagation()}>
            <h3>{edit.id ? "Edit sign" : "New sign"}</h3>
            <label>Label (must match the training class folder name)
              <input value={edit.label} disabled={!!edit.id} onChange={(e) => setEdit({ ...edit, label: e.target.value })} />
            </label>
            <label>Malay text (spoken / shown to user)
              <input value={edit.text_ms} onChange={(e) => setEdit({ ...edit, text_ms: e.target.value })} />
            </label>
            <label>English text
              <input value={edit.text_en} onChange={(e) => setEdit({ ...edit, text_en: e.target.value })} />
            </label>
            <label>Category<input value={edit.category} onChange={(e) => setEdit({ ...edit, category: e.target.value })} /></label>
            <label>Type
              <select value={edit.sign_type} onChange={(e) => setEdit({ ...edit, sign_type: e.target.value })}>
                <option value="isolated">isolated (gloss)</option>
                <option value="continuous">continuous (phrase)</option>
              </select>
            </label>
            <label>Description / how to sign
              <textarea rows={3} value={edit.description} onChange={(e) => setEdit({ ...edit, description: e.target.value })} />
            </label>
            <div className="row end">
              <button className="ghost" onClick={() => setEdit(null)}>Cancel</button>
              <button onClick={save}>Save</button>
            </div>
          </div>
        </div>
      )}

      {videosOf && <Videos sign={videosOf} onClose={() => { setVideosOf(null); load(); }} />}
    </>
  );
}

function Videos({ sign, onClose }) {
  const [vids, setVids] = useState([]);
  const [preview, setPreview] = useState(null);
  const load = () => api.get(`/admin/signs/${sign.id}/videos`).then(setVids);
  useEffect(() => { load(); }, []);

  const upload = async (e) => {
    const fd = new FormData();
    [...e.target.files].forEach((f) => fd.append("videos", f));
    await api.upload(`/admin/signs/${sign.id}/videos`, fd);
    e.target.value = "";
    load();
  };
  const setStatus = async (v, status) => { await api.patch(`/admin/videos/${v.id}`, { status }); load(); };
  const del = async (v) => { await api.del(`/admin/videos/${v.id}`); load(); };
  const play = async (v) => setPreview(await api.blob(`/admin/videos/${v.id}/file`));

  return (
    <div className="modal" onClick={onClose}>
      <div className="card wide" onClick={(e) => e.stopPropagation()}>
        <div className="row between">
          <h3>Videos for “{sign.text_ms}” <code>{sign.label}</code></h3>
          <button className="ghost" onClick={onClose}>Close</button>
        </div>
        <p><small>Collected for the next retraining round. Original Kaggle videos stay in Colab/Drive.</small></p>
        <input type="file" accept="video/*" multiple onChange={upload} />
        {preview && <video src={preview} controls autoPlay className="preview" />}
        <table>
          <thead><tr><th>File</th><th>Source</th><th>Status</th><th></th></tr></thead>
          <tbody>
            {vids.map((v) => (
              <tr key={v.id}>
                <td><button className="link" onClick={() => play(v)}>{v.filename}</button></td>
                <td>{v.source}</td>
                <td><span className={`pill ${v.status}`}>{v.status}</span></td>
                <td className="actions">
                  <button className="ghost" onClick={() => setStatus(v, "approved")}>Approve</button>
                  <button className="ghost" onClick={() => setStatus(v, "rejected")}>Reject</button>
                  <button className="danger" onClick={() => del(v)}>Delete</button>
                </td>
              </tr>
            ))}
            {!vids.length && <tr><td colSpan={4}>No extra videos yet.</td></tr>}
          </tbody>
        </table>
      </div>
    </div>
  );
}
