"""SQLite tables (SQLAlchemy). User-owned data (profile, history, favourites)
lives in Firebase Firestore; system / ML data lives here."""
from datetime import datetime, timezone

from .extensions import db


def now():
    return datetime.now(timezone.utc)


class Sign(db.Model):
    """BIM Dataset Management: one row per sign class the model knows."""
    id = db.Column(db.Integer, primary_key=True)
    label = db.Column(db.String(80), unique=True, nullable=False)   # = class folder name
    text_ms = db.Column(db.String(120), nullable=False)             # Bahasa Melayu output
    text_en = db.Column(db.String(120), nullable=False, default="")  # English output
    category = db.Column(db.String(60), default="medical")
    description = db.Column(db.Text, default="")
    sign_type = db.Column(db.String(20), default="isolated")         # isolated | continuous
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime(timezone=True), default=now)
    videos = db.relationship("SignVideo", backref="sign", cascade="all, delete-orphan")

    def to_dict(self, admin=False):
        d = dict(id=self.id, label=self.label, text_ms=self.text_ms, text_en=self.text_en,
                 category=self.category, sign_type=self.sign_type)
        if admin:
            d.update(description=self.description, is_active=self.is_active,
                     video_count=len(self.videos),
                     approved_videos=sum(v.status == "approved" for v in self.videos),
                     created_at=self.created_at.isoformat() if self.created_at else None)
        return d


class SignVideo(db.Model):
    """Extra training videos collected for future retraining."""
    id = db.Column(db.Integer, primary_key=True)
    sign_id = db.Column(db.Integer, db.ForeignKey("sign.id"), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    source = db.Column(db.String(20), default="admin_upload")   # admin_upload | user_feedback
    status = db.Column(db.String(20), default="pending")        # pending | approved | rejected
    uploaded_by = db.Column(db.String(128))
    created_at = db.Column(db.DateTime(timezone=True), default=now)

    def to_dict(self):
        return dict(id=self.id, sign_id=self.sign_id, filename=self.filename, source=self.source,
                    status=self.status, uploaded_by=self.uploaded_by,
                    created_at=self.created_at.isoformat())


class PredictionLog(db.Model):
    """System analytics: every recognition request (used for response-time results)."""
    id = db.Column(db.Integer, primary_key=True)
    uid = db.Column(db.String(128), index=True)
    label = db.Column(db.String(80))
    confidence = db.Column(db.Float)
    status = db.Column(db.String(20))           # ok | uncertain | no_hands | error
    top3 = db.Column(db.JSON)
    landmark_ms = db.Column(db.Float)
    model_ms = db.Column(db.Float)
    total_ms = db.Column(db.Float)
    clip_saved = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime(timezone=True), default=now, index=True)

    def to_dict(self):
        return dict(id=self.id, uid=self.uid, label=self.label, confidence=self.confidence,
                    status=self.status, top3=self.top3, landmark_ms=self.landmark_ms,
                    model_ms=self.model_ms, total_ms=self.total_ms, clip_saved=self.clip_saved,
                    created_at=self.created_at.isoformat())


class Feedback(db.Model):
    """'Wrong translation' reports from users (the feedback loop)."""
    id = db.Column(db.Integer, primary_key=True)
    prediction_id = db.Column(db.Integer, db.ForeignKey("prediction_log.id"))
    uid = db.Column(db.String(128), index=True)
    predicted_label = db.Column(db.String(80))
    correct_label = db.Column(db.String(80))
    comment = db.Column(db.Text, default="")
    status = db.Column(db.String(20), default="open")  # open | reviewed | added_to_dataset | dismissed
    created_at = db.Column(db.DateTime(timezone=True), default=now)
    prediction = db.relationship("PredictionLog")

    def to_dict(self):
        return dict(id=self.id, prediction_id=self.prediction_id, uid=self.uid,
                    predicted_label=self.predicted_label, correct_label=self.correct_label,
                    comment=self.comment, status=self.status,
                    has_clip=bool(self.prediction and self.prediction.clip_saved),
                    created_at=self.created_at.isoformat())


class ModelVersion(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120))
    arch = db.Column(db.String(40))
    num_classes = db.Column(db.Integer)
    test_accuracy = db.Column(db.Float)
    metrics = db.Column(db.JSON)
    loaded_at = db.Column(db.DateTime(timezone=True), default=now)

    def to_dict(self):
        return dict(id=self.id, name=self.name, arch=self.arch, num_classes=self.num_classes,
                    test_accuracy=self.test_accuracy, metrics=self.metrics,
                    loaded_at=self.loaded_at.isoformat())
