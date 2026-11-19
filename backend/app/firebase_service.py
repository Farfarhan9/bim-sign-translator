"""Firebase Admin SDK: verify ID tokens and manage users.
If the service-account file is missing, Firebase features are disabled and the
app still runs (useful in early development with AUTH_DISABLED=1)."""
import os
import logging

log = logging.getLogger(__name__)
_ready = False


def init_firebase(cred_path: str) -> bool:
    global _ready
    if _ready:
        return True
    if not os.path.exists(cred_path):
        log.warning("Firebase credentials not found at %s - Firebase disabled", cred_path)
        return False
    import firebase_admin
    from firebase_admin import credentials
    if not firebase_admin._apps:
        firebase_admin.initialize_app(credentials.Certificate(cred_path))
    _ready = True
    return True


def is_ready() -> bool:
    return _ready


def verify_token(id_token: str) -> dict:
    from firebase_admin import auth
    return auth.verify_id_token(id_token)


def list_users(limit: int = 1000):
    if not _ready:
        return []
    from firebase_admin import auth
    out = []
    page = auth.list_users(max_results=limit)
    for u in page.users:
        claims = u.custom_claims or {}
        out.append(dict(
            uid=u.uid, email=u.email, display_name=u.display_name, disabled=u.disabled,
            admin=bool(claims.get("admin")),
            created_at=u.user_metadata.creation_timestamp,
            last_sign_in=u.user_metadata.last_sign_in_timestamp))
    return out


def update_user(uid: str, disabled=None, admin=None):
    from firebase_admin import auth
    if disabled is not None:
        auth.update_user(uid, disabled=bool(disabled))
    if admin is not None:
        u = auth.get_user(uid)
        claims = dict(u.custom_claims or {})
        claims["admin"] = bool(admin)
        auth.set_custom_user_claims(uid, claims)


def delete_user(uid: str):
    from firebase_admin import auth
    auth.delete_user(uid)
