import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # backend/
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(BASE_DIR, p)


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev")
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL", "sqlite:///bim.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024            # 50 MB uploads

    MODEL_DIR = _abs(os.getenv("MODEL_DIR", "model"))
    FIREBASE_CREDENTIALS = _abs(os.getenv("FIREBASE_CREDENTIALS", "firebase-service-account.json"))
    AUTH_DISABLED = os.getenv("AUTH_DISABLED", "0") == "1"
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
    CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]

    CLIPS_DIR = os.path.join(INSTANCE_DIR, "clips")            # clips users agreed to share
    DATASET_DIR = os.path.join(INSTANCE_DIR, "dataset")        # admin-managed extra videos
