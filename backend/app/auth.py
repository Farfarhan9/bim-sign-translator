"""Auth decorators. Clients send:  Authorization: Bearer <Firebase ID token>"""
from functools import wraps

from flask import current_app, g, jsonify, request

from . import firebase_service as fb


def _decode():
    if current_app.config["AUTH_DISABLED"]:
        return {"uid": "dev-user", "email": "dev@local", "admin": True}
    h = request.headers.get("Authorization", "")
    if not h.startswith("Bearer ") or not fb.is_ready():
        return None
    try:
        return fb.verify_token(h[7:])
    except Exception as e:                       # expired / invalid token
        current_app.logger.info("token rejected: %s", e)
        return None


def optional_user(f):
    @wraps(f)
    def w(*a, **k):
        g.user = _decode()
        return f(*a, **k)
    return w


def require_user(f):
    @wraps(f)
    def w(*a, **k):
        g.user = _decode()
        if not g.user:
            return jsonify(error="Login required"), 401
        return f(*a, **k)
    return w


def require_admin(f):
    @wraps(f)
    def w(*a, **k):
        g.user = _decode()
        if not g.user:
            return jsonify(error="Login required"), 401
        if not g.user.get("admin"):
            return jsonify(error="Admin only"), 403
        return f(*a, **k)
    return w
