"""Fill the Sign table from model/labels.json (run once after copying the model).

    python scripts/seed_signs.py               # add missing signs
    python scripts/seed_signs.py --csv signs.csv   # optional: label,text_ms,text_en

Then fix the Malay/English display text in the admin dashboard (Signs page).
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import create_app  # noqa: E402
from app.extensions import db  # noqa: E402
from app.models import Sign  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="optional CSV with columns label,text_ms,text_en")
    a = ap.parse_args()
    app = create_app(load_model=False)
    with app.app_context():
        texts = {}
        if a.csv:
            with open(a.csv, encoding="utf-8") as fh:
                texts = {r["label"]: r for r in csv.DictReader(fh)}
        labels = json.load(open(os.path.join(app.config["MODEL_DIR"], "labels.json")))["classes"]
        added = 0
        for lab in labels:
            if Sign.query.filter_by(label=lab).first():
                continue
            t = texts.get(lab, {})
            pretty = lab.replace("_", " ").replace("-", " ").strip().capitalize()
            db.session.add(Sign(label=lab, text_ms=t.get("text_ms") or pretty,
                                text_en=t.get("text_en") or ""))
            added += 1
        db.session.commit()
        print(f"Added {added} signs ({Sign.query.count()} total)")


if __name__ == "__main__":
    main()
