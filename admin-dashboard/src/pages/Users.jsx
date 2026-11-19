import { useEffect, useState } from "react";
import { api } from "../api";

const fmt = (ms) => (ms ? new Date(ms).toLocaleDateString() : "—");

export default function Users() {
  const [rows, setRows] = useState([]);
  const [q, setQ] = useState("");
  const [err, setErr] = useState("");

  const load = () => api.get("/admin/users").then(setRows).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, []);

  const patch = async (u, data) => {
    try { await api.patch(`/admin/users/${u.uid}`, data); load(); } catch (e) { alert(e.message); }
  };
  const remove = async (u) => {
    if (!window.confirm(`Permanently delete ${u.email}?`)) return;
    try { await api.del(`/admin/users/${u.uid}`); load(); } catch (e) { alert(e.message); }
  };

  const shown = rows.filter((u) => `${u.email} ${u.display_name}`.toLowerCase().includes(q.toLowerCase()));

  return (
    <>
      <h1>User Management</h1>
      {err && <p className="error">{err}</p>}
      <input placeholder="Search email or name…" value={q} onChange={(e) => setQ(e.target.value)} />
      <table>
        <thead><tr><th>Email</th><th>Name</th><th>Role</th><th>Recognitions</th><th>Joined</th><th>Last sign-in</th><th>Status</th><th></th></tr></thead>
        <tbody>
          {shown.map((u) => (
            <tr key={u.uid} className={u.disabled ? "muted" : ""}>
              <td>{u.email}</td>
              <td>{u.display_name || "—"}</td>
              <td>{u.admin ? <span className="pill approved">admin</span> : "user"}</td>
              <td>{u.predictions}</td>
              <td>{fmt(u.created_at)}</td>
              <td>{fmt(u.last_sign_in)}</td>
              <td>{u.disabled ? "disabled" : "active"}</td>
              <td className="actions">
                <button className="ghost" onClick={() => patch(u, { disabled: !u.disabled })}>{u.disabled ? "Enable" : "Disable"}</button>
                <button className="ghost" onClick={() => patch(u, { admin: !u.admin })}>{u.admin ? "Remove admin" : "Make admin"}</button>
                <button className="danger" onClick={() => remove(u)}>Delete</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
