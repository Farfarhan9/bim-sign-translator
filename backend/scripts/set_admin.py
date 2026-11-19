"""Give a Firebase user the admin role (needed to log into the dashboard).

    python scripts/set_admin.py you@example.com

The user must sign out and in again (or wait up to 1 h) for the role to apply.
"""
import os
import sys

from dotenv import load_dotenv

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE, ".env"))

import firebase_admin  # noqa: E402
from firebase_admin import auth, credentials  # noqa: E402

cred = os.getenv("FIREBASE_CREDENTIALS", "firebase-service-account.json")
cred = cred if os.path.isabs(cred) else os.path.join(BASE, cred)
firebase_admin.initialize_app(credentials.Certificate(cred))
u = auth.get_user_by_email(sys.argv[1])
auth.set_custom_user_claims(u.uid, {**(u.custom_claims or {}), "admin": True})
print(f"{u.email} ({u.uid}) is now admin")
