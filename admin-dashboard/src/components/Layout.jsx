import { NavLink } from "react-router-dom";
import { useAuth } from "../App";

const links = [
  ["/", "Dashboard"],
  ["/signs", "BIM Dataset"],
  ["/feedback", "Feedback"],
  ["/predictions", "Recognition Logs"],
  ["/users", "Users"],
];

export default function Layout({ children }) {
  const { user, logout } = useAuth();
  return (
    <div className="shell">
      <aside>
        <h2>BIM Admin</h2>
        <nav>
          {links.map(([to, label]) => (
            <NavLink key={to} to={to} end={to === "/"}>
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="me">
          <small>{user?.email}</small>
          <button className="ghost" onClick={logout}>Sign out</button>
        </div>
      </aside>
      <main>{children}</main>
    </div>
  );
}
