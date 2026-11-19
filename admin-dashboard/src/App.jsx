import { createContext, useContext, useEffect, useState } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { onAuthStateChanged, signOut } from "firebase/auth";
import { auth, AUTH_DISABLED } from "./firebase";
import Layout from "./components/Layout";
import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";
import Signs from "./pages/Signs";
import Feedback from "./pages/Feedback";
import Users from "./pages/Users";
import Predictions from "./pages/Predictions";

const AuthCtx = createContext(null);
export const useAuth = () => useContext(AuthCtx);

export default function App() {
  const [state, setState] = useState({ loading: true, user: null, isAdmin: false });

  useEffect(() => {
    if (AUTH_DISABLED || !auth) {
      setState({ loading: false, user: { email: "dev@local" }, isAdmin: true });
      return;
    }
    return onAuthStateChanged(auth, async (u) => {
      if (!u) return setState({ loading: false, user: null, isAdmin: false });
      const tok = await u.getIdTokenResult(true); // force refresh to get latest claims
      setState({ loading: false, user: u, isAdmin: !!tok.claims.admin });
    });
  }, []);

  const logout = () => (auth ? signOut(auth) : null);

  if (state.loading) return <div className="center">Loading…</div>;

  const guard = (el) => {
    if (!state.user) return <Navigate to="/login" replace />;
    if (!state.isAdmin)
      return (
        <div className="center">
          <p>This account is not an administrator.</p>
          <button onClick={logout}>Sign out</button>
        </div>
      );
    return <Layout>{el}</Layout>;
  };

  return (
    <AuthCtx.Provider value={{ ...state, logout }}>
      <Routes>
        <Route path="/login" element={state.user ? <Navigate to="/" /> : <Login />} />
        <Route path="/" element={guard(<Dashboard />)} />
        <Route path="/signs" element={guard(<Signs />)} />
        <Route path="/feedback" element={guard(<Feedback />)} />
        <Route path="/users" element={guard(<Users />)} />
        <Route path="/predictions" element={guard(<Predictions />)} />
        <Route path="*" element={<Navigate to="/" />} />
      </Routes>
    </AuthCtx.Provider>
  );
}
