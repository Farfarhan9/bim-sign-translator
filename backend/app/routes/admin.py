"""Endpoints used by the React admin dashboard (all require an admin token)."""
import io
import os
import shutil
import uuid
import zipfile
from datetime import datetime, timedelta, timezone

from flask import Blueprint, current_app, g, jsonify, request, send_file
from sqlalchemy import func
from werkzeug.utils import secure_filename

from .. import firebase_service as fb
from ..auth import require_admin
from ..extensions import db
from ..models import Feedback, ModelVersion, PredictionLog, Sign, SignVideo

bp = Blueprint("admin", __name__)


# ------------------------------------------------------------------ analytics
@bp.get("/stats")
@require_admin
def stats():
    since = datetime.now(timezone.utc) - timedelta(days=13)
    per_day = (db.session.query(func.date(PredictionLog.created_at), func.count())
               .filter(PredictionLog.created_at >= since)
               .group_by(func.date(PredictionLog.created_at)).all())
    per_day = {str(d): c for d, c in per_day}
    days = [(since + timedelta(days=i)).date().isoformat() for i in range(14)]

    top = (db.session.query(PredictionLog.label, func.count())
           .filter(PredictionLog.status == "ok")
           .group_by(PredictionLog.label).order_by(func.count().desc()).limit(10).all())
    avg = db.session.query(func.avg(PredictionLog.total_ms), func.avg(PredictionLog.landmark_ms),
                           func.avg(PredictionLog.model_ms), func.avg(PredictionLog.confidence)
                           ).filter(PredictionLog.status.in_(["ok", "uncertain"])).one()
    by_status = dict(db.session.query(PredictionLog.status, func.count())
                     .group_by(PredictionLog.status).all())
    users = fb.list_users() if fb.is_ready() else []
    return jsonify(
        total_predictions=PredictionLog.query.count(),
        predictions_by_status=by_status,
        predictions_per_day=[dict(date=d, count=per_day.get(d, 0)) for d in days],
        top_signs=[dict(label=l, count=c) for l, c in top],
        avg_total_ms=round(avg[0] or 0, 1), avg_landmark_ms=round(avg[1] or 0, 1),
        avg_model_ms=round(avg[2] or 0, 1), avg_confidence=round(avg[3] or 0, 3),
        open_feedback=Feedback.query.filter_by(status="open").count(),
        total_users=len(users), active_signs=Sign.query.filter_by(is_active=True).count(),
        model_loaded=current_app.predictor.ready)


@bp.get("/predictions")
@require_admin
def predictions():
    limit = min(int(request.args.get("limit", 100)), 1000)
    rows = PredictionLog.query.order_by(PredictionLog.id.desc()).limit(limit).all()
    return jsonify([r.to_dict() for r in rows])


@bp.get("/model")
@require_admin
def model_info():
    p = current_app.predictor
    versions = ModelVersion.query.order_by(ModelVersion.id.desc()).all()
    return jsonify(loaded=p.ready, error=p.error, meta=p.meta,
                   versions=[v.to_dict() for v in versions])


# ------------------------------------------------------------ sign catalogue
@bp.get("/signs")
@require_admin
def signs():
    return jsonify([s.to_dict(admin=True) for s in Sign.query.order_by(Sign.label).all()])


@bp.post("/signs")
@require_admin
def create_sign():
    d = request.get_json(force=True) or {}
    if not d.get("label") or not d.get("text_ms"):
        return jsonify(error="label and text_ms are required"), 400
    if Sign.query.filter_by(label=d["label"]).first():
        return jsonify(error="label already exists"), 409
    s = Sign(**{k: d[k] for k in ("label", "text_ms", "text_en", "category", "description",
                                  "sign_type", "is_active") if k in d})
    db.session.add(s)
    db.session.commit()
    return jsonify(s.to_dict(admin=True)), 201


@bp.put("/signs/<int:sid>")
@require_admin
def update_sign(sid):
    s = db.get_or_404(Sign, sid)
    d = request.get_json(force=True) or {}
    for k in ("text_ms", "text_en", "category", "description", "sign_type", "is_active"):
        if k in d:
            setattr(s, k, d[k])
    db.session.commit()
    return jsonify(s.to_dict(admin=True))


@bp.delete("/signs/<int:sid>")
@require_admin
def delete_sign(sid):
    s = db.get_or_404(Sign, sid)
    shutil.rmtree(os.path.join(current_app.config["DATASET_DIR"], s.label), ignore_errors=True)
    db.session.delete(s)
    db.session.commit()
    return "", 204


# ------------------------------------------------------- dataset videos
@bp.get("/signs/<int:sid>/videos")
@require_admin
def sign_videos(sid):
    s = db.get_or_404(Sign, sid)
    return jsonify([v.to_dict() for v in s.videos])


@bp.post("/signs/<int:sid>/videos")
@require_admin
def upload_video(sid):
    s = db.get_or_404(Sign, sid)
    files = request.files.getlist("videos")
    if not files:
        return jsonify(error="no files (field name 'videos')"), 400
    folder = os.path.join(current_app.config["DATASET_DIR"], s.label)
    os.makedirs(folder, exist_ok=True)
    out = []
    for f in files:
        name = f"{uuid.uuid4().hex[:8]}_{secure_filename(f.filename or 'clip.mp4')}"
        f.save(os.path.join(folder, name))
        v = SignVideo(sign_id=s.id, filename=name, source="admin_upload", status="approved",
                      uploaded_by=g.user.get("email"))
        db.session.add(v)
        out.append(v)
    db.session.commit()
    return jsonify([v.to_dict() for v in out]), 201


@bp.get("/videos/<int:vid>/file")
@require_admin
def video_file(vid):
    v = db.get_or_404(SignVideo, vid)
    return send_file(os.path.join(current_app.config["DATASET_DIR"], v.sign.label, v.filename))


@bp.patch("/videos/<int:vid>")
@require_admin
def update_video(vid):
    v = db.get_or_404(SignVideo, vid)
    st = (request.get_json(force=True) or {}).get("status")
    if st not in ("pending", "approved", "rejected"):
        return jsonify(error="bad status"), 400
    v.status = st
    db.session.commit()
    return jsonify(v.to_dict())


@bp.delete("/videos/<int:vid>")
@require_admin
def delete_video(vid):
    v = db.get_or_404(SignVideo, vid)
    p = os.path.join(current_app.config["DATASET_DIR"], v.sign.label, v.filename)
    if os.path.exists(p):
        os.remove(p)
    db.session.delete(v)
    db.session.commit()
    return "", 204


@bp.get("/dataset/export")
@require_admin
def export_dataset():
    """ZIP of all APPROVED extra videos as <label>/<file>.mp4 - same layout as the
    Kaggle dataset, so it can be merged and fed straight into the training notebook."""
    buf = io.BytesIO()
    root = current_app.config["DATASET_DIR"]
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for v in SignVideo.query.filter_by(status="approved").all():
            p = os.path.join(root, v.sign.label, v.filename)
            if os.path.exists(p):
                z.write(p, f"{v.sign.label}/{v.filename}")
    buf.seek(0)
    return send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name=f"bim_extra_videos_{datetime.now():%Y%m%d}.zip")


# ------------------------------------------------------------------ feedback
@bp.get("/feedback")
@require_admin
def list_feedback():
    q = Feedback.query
    if request.args.get("status"):
        q = q.filter_by(status=request.args["status"])
    return jsonify([f.to_dict() for f in q.order_by(Feedback.id.desc()).limit(500).all()])


@bp.patch("/feedback/<int:fid>")
@require_admin
def update_feedback(fid):
    f = db.get_or_404(Feedback, fid)
    st = (request.get_json(force=True) or {}).get("status")
    if st not in ("open", "reviewed", "dismissed"):
        return jsonify(error="bad status"), 400
    f.status = st
    db.session.commit()
    return jsonify(f.to_dict())


@bp.get("/feedback/<int:fid>/clip")
@require_admin
def feedback_clip(fid):
    f = db.get_or_404(Feedback, fid)
    clip = _find_clip(f.prediction_id)
    if not clip:
        return jsonify(error="no clip saved"), 404
    return send_file(clip)


@bp.post("/feedback/<int:fid>/add-to-dataset")
@require_admin
def feedback_to_dataset(fid):
    """Closes the feedback loop: the user's clip + the CORRECT label become a new
    (pending) training video for the next retraining round."""
    f = db.get_or_404(Feedback, fid)
    clip = _find_clip(f.prediction_id)
    s = Sign.query.filter_by(label=f.correct_label).first()
    if not clip or not s:
        return jsonify(error="clip or correct sign not found"), 400
    folder = os.path.join(current_app.config["DATASET_DIR"], s.label)
    os.makedirs(folder, exist_ok=True)
    name = f"fb{f.id}_{os.path.basename(clip)}"
    shutil.copy(clip, os.path.join(folder, name))
    db.session.add(SignVideo(sign_id=s.id, filename=name, source="user_feedback",
                             status="pending", uploaded_by=f.uid))
    f.status = "added_to_dataset"
    db.session.commit()
    return jsonify(f.to_dict())


def _find_clip(pid):
    if pid is None:
        return None
    d = current_app.config["CLIPS_DIR"]
    for n in os.listdir(d):
        if os.path.splitext(n)[0] == str(pid):
            return os.path.join(d, n)
    return None


# --------------------------------------------------------------------- users
@bp.get("/users")
@require_admin
def users():
    if not fb.is_ready():
        return jsonify(error="Firebase not configured on server"), 503
    rows = fb.list_users()
    counts = dict(db.session.query(PredictionLog.uid, func.count()).group_by(PredictionLog.uid).all())
    for r in rows:
        r["predictions"] = counts.get(r["uid"], 0)
    return jsonify(rows)


@bp.patch("/users/<uid>")
@require_admin
def update_user(uid):
    if not fb.is_ready():
        return jsonify(error="Firebase not configured on server"), 503
    d = request.get_json(force=True) or {}
    if uid == g.user.get("uid") and (d.get("disabled") or d.get("admin") is False):
        return jsonify(error="You cannot disable or demote yourself"), 400
    fb.update_user(uid, disabled=d.get("disabled"), admin=d.get("admin"))
    return jsonify(ok=True)


@bp.delete("/users/<uid>")
@require_admin
def delete_user(uid):
    if not fb.is_ready():
        return jsonify(error="Firebase not configured on server"), 503
    if uid == g.user.get("uid"):
        return jsonify(error="You cannot delete yourself"), 400
    fb.delete_user(uid)
    return "", 204
