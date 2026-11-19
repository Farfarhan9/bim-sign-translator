import { initializeApp } from "firebase/app";
import { getAuth } from "firebase/auth";

export const AUTH_DISABLED = import.meta.env.VITE_AUTH_DISABLED === "1";

const cfg = {
  apiKey: import.meta.env.VITE_FIREBASE_API_KEY,
  authDomain: import.meta.env.VITE_FIREBASE_AUTH_DOMAIN,
  projectId: import.meta.env.VITE_FIREBASE_PROJECT_ID,
  appId: import.meta.env.VITE_FIREBASE_APP_ID,
};

export const auth = cfg.apiKey ? getAuth(initializeApp(cfg)) : null;
