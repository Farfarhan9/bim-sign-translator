# AI-Powered Real-Time BIM (Bahasa Isyarat Malaysia) Recognition & Translation

Final Year Project: mobile app (Flutter) + admin dashboard (React) + API (Flask)
+ CNN-LSTM model (TensorFlow/Keras, MediaPipe landmarks, trained on Google Colab).

**Start here → [`docs/GUIDE.md`](docs/GUIDE.md)** (step-by-step, stage by stage)
Chapter 1 feedback → [`docs/CHAPTER1_REVIEW.md`](docs/CHAPTER1_REVIEW.md)

| Folder | What | Run |
|---|---|---|
| `ml/` | dataset inspection, landmark extraction, training, evaluation | Colab notebook `ml/notebooks/BIM_train_colab.ipynb` |
| `backend/` | Flask API + SQLite + Firebase Admin | `python run.py` |
| `admin-dashboard/` | React (Vite) admin web app | `npm run dev` |
| `mobile_app/` | Flutter user app | `flutter run` |
| `firebase/` | Firestore security rules | paste in Firebase console |

Dataset: *Malaysian Sign Language in Medical Context*, Kaggle (arkuuu21/msl-medical).
