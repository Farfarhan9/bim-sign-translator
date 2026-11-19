import json
import logging
import os
import sys

from dotenv import load_dotenv
from flask import Flask
from flask_cors import CORS

from .config import BASE_DIR, INSTANCE_DIR, Config
from .extensions import db

# make the shared ../ml/bimcore package importable (single source of truth)
ML_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "ml"))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)


def create_app(load_model: bool = True) -> Flask:
    load_dotenv(os.path.join(BASE_DIR, ".env"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    os.makedirs(INSTANCE_DIR, exist_ok=True)
    app = Flask(__name__, instance_path=INSTANCE_DIR)
    app.config.from_object(Config())
    os.makedirs(app.config["CLIPS_DIR"], exist_ok=True)
    os.makedirs(app.config["DATASET_DIR"], exist_ok=True)

    CORS(app, resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}})
    db.init_app(app)

    from . import firebase_service
    firebase_service.init_firebase(app.config["FIREBASE_CREDENTIALS"])

    from .inference import Predictor
    app.predictor = Predictor(app.config["MODEL_DIR"], app.config["CONFIDENCE_THRESHOLD"])

    from .routes.public import bp as public_bp
    from .routes.admin import bp as admin_bp
    app.register_blueprint(public_bp, url_prefix="/api")
    app.register_blueprint(admin_bp, url_prefix="/api/admin")

    with app.app_context():
        db.create_all()
        if load_model and app.predictor.load():
            _register_model_version(app)
    return app


def _register_model_version(app):
    from .models import ModelVersion
    meta = app.predictor.meta
    metrics = None
    mpath = os.path.join(app.config["MODEL_DIR"], "eval_metrics.json")
    if os.path.exists(mpath):
        metrics = json.load(open(mpath))
    last = ModelVersion.query.order_by(ModelVersion.id.desc()).first()
    if last and last.num_classes == len(meta["classes"]) and last.test_accuracy == meta.get("test_accuracy"):
        return
    db.session.add(ModelVersion(name=os.path.basename(app.config["MODEL_DIR"]) + "/bim_model.keras",
                                arch=meta.get("arch"), num_classes=len(meta["classes"]),
                                test_accuracy=meta.get("test_accuracy"), metrics=metrics))
    db.session.commit()
