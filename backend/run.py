"""Start the API:  python run.py
host=0.0.0.0 so your PHONE (same Wi-Fi) can reach it at http://<laptop-ip>:5000"""
import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    # threaded=True lets health/signs calls run while a prediction is processing
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)),
            debug=os.getenv("FLASK_DEBUG") == "1", use_reloader=False, threaded=True)
