"""Endpoints used by the Flutter mobile app."""
import os
import shutil
import tempfile
import time

from flask import Blueprint, current_app, g, jsonify, request

from ..auth import optional_user, require_user
from ..extensions import db
from ..models import Feedback, PredictionLog, Sign

bp = Blueprint("public", __name__)


def _sign_text_map():
    return {s.label: s for s in Sign.query.all()}


def _decorate(item: dict, signs: dict) -> dict:
    s = signs.get(item["label"]) if item.get("label") else None
    item["text_ms"] = s.text_ms if s else (item.get("label") or "").replace("_", " ")
    item["text_en"] = s.text_en if s else ""
    return item


@bp.get("/health")
def health():
    p = current_app.predictor
    return jsonify(status="ok", model_loaded=p.ready, model_error=p.error,
                   num_classes=len(p.classes))


@bp.get("/signs")
def list_signs():
    signs = Sign.query.filter_by(is_active=True).order_by(Sign.text_ms).all()
    return jsonify([s.to_dict() for s in signs])


@bp.post("/predict")
@optional_user
def predict():
    """multipart/form-data: video=<mp4 file>, keep_clip=0|1"""
    p = current_app.predictor
    if not p.ready:
        return jsonify(error=p.error or "Model not loaded"), 503
    f = request.files.get("video")
    if not f:
        return jsonify(error="No 'video' file in request"), 400

    t0 = time.perf_counter()
    suffix = os.path.splitext(f.filename or "clip.mp4")[1] or ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        f.save(tmp)
        try:
            res = p.predict_video(tmp)
        except Exception as e:
            current_app.logger.exception("prediction failed")
            return jsonify(error=f"Could not process video: {e}"), 422
        total_ms = (time.perf_counter() - t0) * 1000

        uid = g.user["uid"] if g.user else None
        keep = request.form.get("keep_clip") == "1" and res["status"] != "no_hands"
        log = PredictionLog(uid=uid, label=res["label"], confidence=res["confidence"],
                            status=res["status"], top3=res["top3"],
                            landmark_ms=res["landmark_ms"], model_ms=res["model_ms"],
                            total_ms=total_ms, clip_saved=keep)
        db.session.add(log)
        db.session.commit()
        if keep:   # user consented: keep clip so admins can add it to the dataset later
            shutil.copy(tmp, os.path.join(current_app.config["CLIPS_DIR"], f"{log.id}{suffix}"))
    finally:
        os.remove(tmp)

    signs = _sign_text_map()
    res = _decorate(res, signs)
    res["top3"] = [_decorate(t, signs) for t in res["top3"]]
    res.update(prediction_id=log.id, total_ms=round(total_ms, 1))
    return jsonify(res)


@bp.post("/predict/landmarks")
@optional_user
def predict_landmarks():
    """JSON {"landmarks": [[201 floats or null], ...], "width": W, "height": H}
    width/height = camera frame size (needed for the frame-shape correction)."""
    p = current_app.predictor
    if not p.ready:
        return jsonify(error=p.error or "Model not loaded"), 503
    data = request.get_json(force=True)
    rows = [[float("nan") if v is None else v for v in r] for r in data.get("landmarks", [])]
    res = p.predict_raw(rows, data.get("width"), data.get("height"))
    signs = _sign_text_map()
    res = _decorate(res, signs)
    res["top3"] = [_decorate(t, signs) for t in res["top3"]]
    return jsonify(res)


@bp.post("/feedback")
@require_user
def feedback():
    """JSON {prediction_id, predicted_label, correct_label, comment}"""
    d = request.get_json(force=True) or {}
    pid = d.get("prediction_id")
    if pid is not None and not db.session.get(PredictionLog, pid):
        pid = None
    fb = Feedback(prediction_id=pid, uid=g.user["uid"],
                  predicted_label=d.get("predicted_label"),
                  correct_label=d.get("correct_label"),
                  comment=(d.get("comment") or "")[:1000])
    db.session.add(fb)
    db.session.commit()
    return jsonify(fb.to_dict()), 201
