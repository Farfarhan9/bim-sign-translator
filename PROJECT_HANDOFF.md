# PROJECT_HANDOFF.md: BIM Sign Translator (Final Year Project)

> Handoff from a Claude web chat (13–28 Nov 2026) to an AI coding agent (Cline + DeepSeek in VS Code).
> The user is **Farhan**, a final-year (PSM) student in Malaysia, timezone Asia/Singapore.
> This file is self-contained. Items marked **TODO** are unknown and must be checked with the user. Do not invent them.

---

## 0. How to use this file (for the agent)

1. Read sections 1–7 before changing any code.
2. The **user's GitHub repo is the source of truth**, not this file. The user changed several files after they were generated (section 7.1). Before you edit a file, open it from the repo.
3. The user runs the training in **Google Colab** and everything else on a **Windows laptop**. The agent cannot run Colab. It gives the user exact cells and commands to run, then interprets the output they paste back.
4. Work stage by stage. Each stage ends with a checkpoint. Do not start the next stage until the user confirms the checkpoint.
5. Explain things simply. The user is learning; they asked for step-by-step instructions and said earlier instructions "lacked step-by-step".

---

## 1. Project overview and goal

**Title (from Chapter 1):** *AI-Powered Real-Time Malaysian Sign Language (BIM) Recognition and Translation Application.*

**Goal:** a phone camera records a person signing **Bahasa Isyarat Malaysia (BIM)**. The system recognises the sign and outputs **text + speech** (Malay, optionally English). A **web admin dashboard** handles user management, dataset management, feedback review and analytics.

**Scope:**
- **40 isolated (gloss) signs** first.
- **10 continuous signs** later (classes 41–50). Not started.

**Dataset:** Kaggle *"Malaysian Sign Language in Medical Context"* by `arkuuu21` (`arkuuu21/msl-medical`). MP4 videos, 50 classes. Folders `1`–`40` are gloss signs and `41`–`50` are continuous signs (confirmed by the user). Signs are medical-related, e.g. *Gigi* (teeth), *Mulut* (mouth), *Lidah* (tongue), *Mata* (eye), *Sakit Kepala* (headache), *Sakit tekak* (sore throat), *Sakit pinggang* (back pain).

**Thesis objectives (Chapter 1, as the user wrote them):**
- **O1:** design a deep learning CNN-LSTM model for real-time recognition of selected BIM signs.
- **O2:** develop the app with these modules: real-time recognition, BIM dataset management, language output, recognition history, user profile, and admin management.
- **O3:** evaluate recognition performance (accuracy, precision, recall, F1, confusion matrix), response time, and usability with target users.

**7 modules.**
- **Main:** Real-Time Recognition & Conversion; Language Output.
- **Secondary:** BIM Dataset Management; Recognition History & Favorites; User Profile & Personalization; Administrator Management; System Analytics & Feedback.

---

## 2. Current status

### Done ✅
| Item | Notes |
|---|---|
| Full repo skeleton generated (ML, Flask, React, Flutter, Firebase rules, docs) | Pushed by the user to `https://github.com/Farfarhan9/bim-sign-translator.git` |
| Chapter 1 review written | `docs/CHAPTER1_REVIEW.md` |
| **Stage 3 (Colab): dataset inspect → landmark extraction → training → evaluation** | The user adapted the notebook (section 7.1) |
| CNN-LSTM trained and evaluated | Test accuracy **0.7302**, top-3 **0.9444**, F1-macro **0.7253** (section 4.6) |
| LSTM baseline trained and evaluated | Test accuracy **0.6984**, top-3 **0.8968**, F1-macro **0.6973** |
| Laptop webcam test with `webcam_clip_test.py` | Two clips tested, both wrong (section 7.3) |

### Partially done 🟡
| Item | State |
|---|---|
| **Stage 4: test the model on the laptop** | The model runs on the laptop webcam, but live accuracy is poor. **Diagnosis not done yet. This is the current task.** |
| New temporal-crop augmentation in `ml/bimcore/features.py` | The user pasted the new `features.py` locally. **Not known whether it was committed/pushed (TODO). The model has NOT been retrained with it.** |
| New scripts `ml/scripts/webcam_clip_test.py`, `add_recordings.py`, `diagnose_clip.py` | `webcam_clip_test.py` exists on the laptop (the user ran it). Whether `add_recordings.py` and `diagnose_clip.py` are in the repo or pushed: **TODO**. |
| TFLite export (notebook cell 8) | The user **skipped** it because it "has errors when run". It is optional and not needed for the architecture. Error text unknown (TODO). |

### Not started ⬜
- The **"Step 1: 5-minute camera-setup experiment"**. The user explicitly said they have **not** done it or anything after it.
- `diagnose_clip.py` runs; retraining as `cnn_lstm_v2`; recording own clips (`--collect`).
- **Stage 5** Firebase project setup.
- **Stage 6** Flask backend running with the model.
- **Stage 7** React admin dashboard running.
- **Stage 8** Flutter app built on the phone.
- **Stage 9** evaluation with users (SUS, response time, live accuracy).
- **Stage 10** continuous signs 41–50.
- **Stage 11** remote deployment.
- Applying the Chapter 1 corrections to the thesis (the user's job; status unknown).

---

## 3. File / repository map

Repo root: `bim-sign-translator/` (on the laptop the guide suggested `C:\dev\bim-sign-translator`; actual path is **TODO**).

```
bim-sign-translator/
├── README.md                         # short overview, links to docs
├── .gitignore                        # blocks .env, firebase keys, kaggle.json, data/, models/, node_modules, build
├── docs/
│   ├── GUIDE.md                      # stage-by-stage build guide (Stages 0–11, troubleshooting, timeline)
│   └── CHAPTER1_REVIEW.md            # corrections for thesis Chapter 1
├── firebase/
│   └── firestore.rules               # users/{uid} and users/{uid}/history/{docId}: owner-only read/write
├── ml/
│   ├── requirements.txt              # mediapipe>=0.10.14, opencv-python, numpy<2.3, scikit-learn, matplotlib, tensorflow>=2.16
│   ├── bimcore/                      # SHARED code: used by training AND by the Flask backend (single source of truth)
│   │   ├── __init__.py
│   │   ├── config.py                 # SEQ_LEN, MAX_FRAMES, FRAME_WIDTH, landmark dims, MediaPipe model URLs, VIDEO_EXTS
│   │   ├── landmarks.py              # MediaPipe Tasks API: ensure_models(), read_frames(), class LandmarkExtractor
│   │   ├── features.py               # pure NumPy: interpolate_gaps, normalize_sequence, resample, trim_idle,
│   │   │                             #   raw_to_model_input, hand_presence_ratio, mirror, augment
│   │   └── model.py                  # Keras: build_cnn_lstm(), build_lstm(), ARCHS dict
│   ├── scripts/
│   │   ├── inspect_dataset.py        # STAGE 1: walk dataset → data/dataset_index.csv, classes_all.txt, classes.txt
│   │   ├── extract_landmarks.py      # STAGE 2: MediaPipe per video → data/raw/<label>/<video>.npy (cache) + data/landmarks.npz
│   │   ├── train.py                  # STAGE 3: train cnn_lstm | lstm → bim_model.keras, labels.json, splits.npz, history.png/json
│   │   ├── evaluate.py               # STAGE 4: eval_metrics.json, eval_report.txt, confusion_matrix.png, most_confused.csv
│   │   ├── export_tflite.py          # optional TFLite export (user hit errors, skipped)
│   │   ├── predict_video.py          # CLI: predict a single .mp4
│   │   ├── webcam_demo.py            # sliding-window live demo (harsh test; not representative of the app)
│   │   ├── webcam_clip_test.py       # NEW: SPACE → 3-2-1 → record N s → predict top-3; --collect LABEL saves clips
│   │   ├── add_recordings.py         # NEW: append my_recordings/<label>/*.mp4 to landmarks.npz → landmarks_plus.npz (group="self")
│   │   └── diagnose_clip.py          # NEW: compare one live clip vs dataset (framing, mirror test, fingertip-height plot)
│   ├── notebooks/BIM_train_colab.ipynb   # Colab notebook (the USER MODIFIED their copy, section 7.1)
│   ├── data/ models/ mediapipe_models/   # git-ignored (.gitkeep only); real data lives on Google Drive
├── backend/                          # Flask API (NOT run yet)
│   ├── requirements.txt              # flask>=3.0, flask-cors>=4.0, flask-sqlalchemy>=3.1, python-dotenv, firebase-admin>=6.5,
│   │                                 #   numpy, opencv-python, mediapipe, tensorflow (MUST equal Colab version)
│   ├── .env.example                  # FLASK_DEBUG, SECRET_KEY, DATABASE_URL, MODEL_DIR, FIREBASE_CREDENTIALS, AUTH_DISABLED,
│   │                                 #   CONFIDENCE_THRESHOLD, CORS_ORIGINS
│   ├── run.py                        # app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
│   ├── signs_template.csv            # label,text_ms,text_en
│   ├── model/README.md               # put bim_model.keras + labels.json (+ eval_metrics.json) here
│   ├── scripts/seed_signs.py         # fill Sign table from model/labels.json (+ optional --csv)
│   ├── scripts/set_admin.py          # give a Firebase user custom claim admin=true (arg: email)
│   └── app/
│       ├── __init__.py               # create_app(load_model=True); adds ../ml to sys.path; registers blueprints; db.create_all
│       ├── config.py                 # Config class; CLIPS_DIR=instance/clips, DATASET_DIR=instance/dataset
│       ├── extensions.py             # db = SQLAlchemy()
│       ├── models.py                 # Sign, SignVideo, PredictionLog, Feedback, ModelVersion
│       ├── auth.py                   # optional_user, require_user, require_admin (Firebase ID token; AUTH_DISABLED bypass)
│       ├── firebase_service.py       # init_firebase, verify_token, list_users, update_user, delete_user
│       ├── inference.py              # class Predictor: load(), predict_video(path), predict_raw(list); threading.Lock
│       └── routes/
│           ├── public.py             # /api/health, /api/signs, /api/predict, /api/predict/landmarks, /api/feedback
│           └── admin.py              # /api/admin/* (stats, predictions, model, signs CRUD, videos, dataset export,
│                                     #   feedback, add-to-dataset, users)
├── admin-dashboard/                  # React 18 + Vite 5 (NOT run yet)
│   ├── package.json                  # firebase ^11, react ^18.3.1, react-router-dom ^6.28, recharts ^2.13, vite ^5.4, @vitejs/plugin-react ^4.3
│   ├── .env.example                  # VITE_API_URL, VITE_AUTH_DISABLED, VITE_FIREBASE_API_KEY/AUTH_DOMAIN/PROJECT_ID/APP_ID
│   ├── index.html, vite.config.js (port 5173)
│   └── src/
│       ├── main.jsx, App.jsx         # router + auth context (useAuth); admin claim check via getIdTokenResult(true)
│       ├── firebase.js, api.js       # api.get/post/put/patch/del/upload/blob with Bearer token
│       ├── styles.css
│       ├── components/Layout.jsx     # sidebar nav
│       └── pages/                    # Login, Dashboard (recharts), Signs (+videos modal), Feedback, Users, Predictions (CSV export)
└── mobile_app/                       # Flutter (only lib/ + pubspec.yaml; android/ NOT generated yet)
    ├── pubspec.yaml                  # deps unversioned on purpose: camera, http, firebase_core, firebase_auth, cloud_firestore,
    │                                 #   flutter_tts, shared_preferences, intl; dev: flutter_test, flutter_lints
    ├── android_snippets/README.md, AndroidManifest_additions.xml   # permissions, usesCleartextTraffic, minSdk 23, gradle RAM
    └── lib/
        ├── main.dart                 # Firebase init, AuthGate (stateful; loads settings once per uid), text scale from settings
        ├── config.dart               # kDefaultServerUrl='http://192.168.1.10:5000' (placeholder), kClipDuration=2500 ms
        ├── firebase_options.dart     # NOT in repo: generated by `flutterfire configure` (git-ignored)
        ├── models/recognition_result.dart   # Candidate, RecognitionResult, SignInfo
        ├── services/api_service.dart        # health(), predict(path, keepClip), signs(), sendFeedback()
        ├── services/history_service.dart    # Firestore users/{uid}/history: add, stream, setFavorite, delete, clearAll
        ├── services/settings_service.dart   # AppSettings (language, textScale, speechRate, autoSpeak, shareClips) + serverUrl
        ├── services/tts_service.dart        # flutter_tts; ms-MY → id-ID → en-US fallback
        ├── screens/login_screen.dart, register_screen.dart, home_shell.dart (NavigationBar, 3 tabs)
        ├── screens/recognize_screen.dart    # camera; "Sign once" (3-2-1 + 1 clip) and "Live mode" (clip loop, ≤2 uploads pending)
        ├── screens/history_screen.dart      # search, All/Favourites chips, swipe delete, tap = speak
        ├── screens/profile_screen.dart      # name, language, text size, speech rate, auto speak, share clips consent, server URL test
        └── widgets/feedback_sheet.dart      # report wrong translation → POST /api/feedback
```

**Google Drive layout used by the notebook:**
- `MyDrive/bim/kaggle.json`: secret, never commit.
- `MyDrive/bim/data/`, which is `OUT`, holding:
  - `dataset_index.csv`, `classes_all.txt`, `classes.txt`, `landmarks.npz`
  - `raw/<label>/*.npy`
- `MyDrive/bim/models/cnn_lstm/` and `MyDrive/bim/models/lstm_baseline/`, which is `MODELS`.
- Colab dataset root: `DATA_ROOT = '/content/dataset'`.

---

## 4. Completed work and important implementation details

### 4.1 Architecture (decided)
```
Flutter app ── records 2.5 s .mp4 clip ──POST /api/predict (multipart 'video', Firebase ID token)──► Flask (laptop)
   │                                                                                                 │ bimcore: MediaPipe → features → CNN-LSTM
   ├─ Firebase Auth (login)                                                                          │ SQLite: Sign, SignVideo, PredictionLog,
   └─ Firestore users/{uid} (settings) + users/{uid}/history (history/favourites)                    │         Feedback, ModelVersion
React admin dashboard ──/api/admin/* (admin custom claim)──────────────────────────────────────────► │ firebase-admin: verify tokens, manage users
Google Colab: Kaggle → extract → train → bim_model.keras + labels.json → copy to backend/model/
```
- **Inference runs on the Flask server, not on the phone.** The server imports the same `ml/bimcore` code used in training, so its features match training exactly.
- `/api/predict/landmarks` exists for a possible future client that extracts landmarks on the device.

### 4.2 Feature pipeline (`ml/bimcore/config.py`, `features.py`, `landmarks.py`)
- `SEQ_LEN = 30`, `MAX_FRAMES = 60`, `FRAME_WIDTH = 480`.
- Per frame:
  - **25 pose points** (MediaPipe Pose indices 0–24: face reference points, shoulders, elbows, wrists, hips).
  - **21 left-hand + 21 right-hand points**.
  - Each point is (x, y, z), so **FEATURE_DIM = 75 + 63 + 63 = 201**, laid out as `[pose | left hand | right hand]`. A missing landmark is NaN in the raw data.
- MediaPipe **Tasks API**, not the deprecated `mp.solutions.holistic`:
  - `HandLandmarker` (num_hands=2, confidence 0.4) and `PoseLandmarker` (lite), both in `RunningMode.VIDEO`.
  - The timestamp `self._ts` increases monotonically across every call; it gets +1000 between clips.
  - A hand's slot comes from the handedness `category_name == "Left"`. If both hands get the same label, the second goes into the other slot.
- `raw_to_model_input(raw)` = `trim_idle` → `interpolate_gaps(max_gap=4)` → `normalize_sequence` → `resample(30)`.
  - `normalize_sequence`: origin = midpoint of shoulders 11/12, unit = shoulder width. If shoulders aren't detected, it reuses the last valid values (default centre (0.5, 0.5), scale 0.3). Then NaN → 0 and clip to ±10.
- `augment()` (training only):
  - rotation ±15°, scale 0.85–1.15, shift ±0.15, jitter σ=0.01
  - **NEW temporal crop** (p=0.7, up to 15% at each end)
  - speed 0.8–1.2×
  - random hand dropout on 1–3 frames (p=0.3)
  - `mirror()` (p=0.5): negates x, swaps the pose left/right pairs and the two hand blocks

### 4.3 Model (`ml/bimcore/model.py`)
- **CNN-LSTM:**
  - Input (30, 201)
  - Conv1D 64, k3, same, L2 1e-4 → BN → ReLU
  - Conv1D 128 → BN → ReLU
  - MaxPool1D(2) → Dropout 0.3
  - Conv1D 128 → BN → ReLU
  - LSTM 128 (return_sequences) → Dropout 0.3 → LSTM 64
  - Dense 128 relu (L2) → Dropout 0.4 → Dense softmax (name `probs`)
- **Baseline LSTM:** LSTM 128 → Dropout → LSTM 64 → Dense 128 → Dropout 0.4 → softmax.
- **Training (`train.py`):**
  - Adam lr 1e-3; `CategoricalCrossentropy(label_smoothing=0.1)`; batch 32; up to 300 epochs.
  - Callbacks: `ModelCheckpoint(val_accuracy)`, `EarlyStopping(patience=50, restore_best_weights)`, `ReduceLROnPlateau(val_loss, 0.5, 15, min 1e-5)`.
  - Augmentation runs through `tf.numpy_function`.
- **Split:**
  - `--split random` (default): stratified 70/15/15, seed 42.
  - `--split signer`: uses `StratifiedGroupKFold` on `groups`, which needs `--group-regex` at extraction.
  - Splits are saved to `splits.npz`, so evaluating the same model directory reuses the same test set.
- `labels.json` keys: `classes, arch, seq_len, feature_dim, max_frames, frame_width, split, test_accuracy, tf_version`.

### 4.4 Backend details (written, not yet run)
- **Response from `POST /api/predict`:**
  - `status`: `ok` | `uncertain` (below `CONFIDENCE_THRESHOLD`, default 0.5) | `no_hands` (hand presence below 0.1)
  - `label`, `confidence`, `top3[]`, `text_ms`, `text_en`
  - timings: `landmark_ms`, `model_ms`, `total_ms`
  - `prediction_id`
- `keep_clip=1` (user consent) saves the clip to `instance/clips/<prediction_id>.mp4`.
- **Feedback loop:** a user reports a wrong result (`/api/feedback`). An admin clicks **add-to-dataset**, which copies the clip into `instance/dataset/<correct_label>/` as a pending `SignVideo`. `/api/admin/dataset/export` returns a zip of approved videos laid out as `<label>/*.mp4`.
- **`AUTH_DISABLED=1`** treats every request as admin uid `dev-user`. Use it for early local tests only.

### 4.5 Data split of responsibilities
- **Firestore:** user-owned data (profile/settings, history, favourites).
- **SQLite:** system and ML data (signs, extra videos, prediction logs with timings, feedback, model versions).

### 4.6 Evaluation results (test set, n=126, about 3 clips per class)
| Metric | CNN-LSTM (`models/cnn_lstm`) | LSTM baseline (`models/lstm_baseline`) |
|---|---|---|
| accuracy | 0.7302 | 0.6984 |
| top-3 accuracy | 0.9444 | 0.8968 |
| precision (macro) | 0.7535 | 0.7235 |
| recall (macro) | 0.7354 | 0.7042 |
| F1 (macro) | 0.7253 | 0.6973 |
| F1 (weighted) | 0.7225 | 0.6938 |
| model latency (Colab GPU, 1 sample) | 35.5 ms | 26.4 ms |

- **CNN-LSTM classes with F1 = 0:** 14, 24, 37.
- **CNN-LSTM weak classes:** 10 (0.286), 11 (0.222), 12 (0.286), 9 (0.5), 13 (0.5), 7 (precision 0.375).
- **`most_confused.csv` (CNN-LSTM),** as (count, actual → predicted):
  - (3, 24 → 7), (2, 37 → 11), (2, 32 → 40), (2, 16 → 6), (2, 14 → 10), (2, 12 → 11)
  - (1, 9 → 7), (1, 9 → 14), (1, 6 → 16), (1, 5 → 26), (1, 37 → 32), (1, 36 → 15), (1, 3 → 29), (1, 28 → 24), (1, 27 → 7)
- **Interpretation given to the user:**
  - Decent for a first model; top-3 is high, so most errors are between similar signs.
  - The test set is tiny: each class score can only be 0, 33, 67 or 100%.
  - The CNN-LSTM vs LSTM gap is about 4 clips. That is **not significant**, so the thesis must not overclaim.
  - The random split probably has the same signers in train and test, so 73% is optimistic for a new signer.

---

## 5. The immediate next task

### Task: find out why live webcam recognition is poor, then fix it

**Context.** On the laptop webcam via `webcam_clip_test.py` (3 s clips, about 10 fps), with the user sitting on the floor and the laptop on a low Japanese-style table:
```
Signed Gigi → fps=10.3 hands-in-frames=68% -> [('Mulut', 0.157), ('Lidah', 0.126), ('Sakit pinggang', 0.092)]
Signed Mata → fps=10.1 hands-in-frames=71% -> [('Sakit Kepala', 0.727), ('Sakit tekak', 0.035), ('Gigi', 0.034)]
```
- **Gigi:** near-uniform probabilities, so the input is out-of-distribution, yet the guesses are mouth-area signs.
- **Mata:** confidently wrong, and the guess is another upper-face sign.

**Leading hypothesis (unconfirmed).** The camera setup doesn't match the dataset:
- The low camera angle distorts hand height relative to the face.
- The user is close to the camera, with shoulders and elbows near the frame edge.
- Hands go out of frame at rest (about 30% of frames have no hands).
- Low fps blurs fast movement.
- Less likely: a left/right mirror mismatch.

These face-location signs (Gigi/Mulut/Lidah/Mata/Kepala) differ mainly in exact hand position relative to the face.

**Steps (in order; the user has done none of them):**

**A. Camera-setup experiment** (user action, about 5 min):
- Laptop raised so the camera is at **eye level** (or a chair at a normal table).
- Sit back so the **waist is visible**.
- Hands stay **in frame while resting**.
- Light in front of the user.
- Re-test Gigi and Mata (and a few others) with:
  ```
  python scripts/webcam_clip_test.py --model-dir models/cnn_lstm --seconds 3
  ```
- Then repeat once with `--no-flip` to test mirroring.
- Set `--seconds` to roughly the average gloss duration in `dataset_index.csv` (column `seconds`). **TODO:** compute it, e.g. with `pandas`, for labels 1–40.

**B. Diagnosis** (only if A doesn't fix it):
1. Record a clip with `--collect Gigi`. This saves `my_recordings/Gigi/<unix_ts>.mp4`, un-mirrored.
2. Upload it to `MyDrive/bim/my_recordings/` and run `diagnose_clip.py` in Colab (command in section 9.3).
3. Interpret the three outputs:
   - **framing:** values flagged `<-- very different`
   - **mirror test:** if only the mirrored version is correct, it's a handedness issue
   - **fingertip-height-above-nose plot:** the black line (user) against green (expected class) and red (predicted class)

**C. Retrain with the temporal-crop augmentation:**
1. Commit and push `ml/bimcore/features.py` and the 3 new scripts.
2. In Colab, run cells 1–3, set `OUT`/`MODELS`, and **skip 4b and 5** (no re-extraction needed).
3. Train into `$MODELS/cnn_lstm_v2`, then evaluate.
4. Download, then test live.

**D. Own recordings** (after A–C): 8–10 clips per weak class (and some for the others) via `--collect <label>`. Then run `add_recordings.py` → `landmarks_plus.npz` → retrain → `cnn_lstm_v3`. Ideally 2–3 other people record too.

**Acceptance criteria:**
- [ ] The user has reported results of experiment A (before and after the setup change), with the printed `fps` and `hands-in-frames` lines.
- [ ] The root cause is identified and written down: framing/angle vs mirror vs model generalisation. Backed by `diagnose_clip.py` output if A didn't fix it.
- [ ] `cnn_lstm_v2` is trained with the temporal-crop augmentation. `eval_metrics.json` is compared with v1 (0.7302 acc). Offline accuracy is not much lower than v1, roughly ±3 points.
- [ ] Live test: at least **8 of 10 attempts** correct (top-1) on 5 chosen gloss signs, with a correct setup, using the best model. This is a suggested target; agree it with the user.
- [ ] The class-label naming question in section 10 is resolved.

---

## 6. Decisions, constraints and preferences

**Tech stack** (the user's choice, kept): Python, OpenCV, MediaPipe, TensorFlow/Keras, Flask, React, SQLite + Firebase (Auth + Firestore), Flutter/Dart, Google Colab for training, VS Code as editor.

**Changes from the user's original plan** (accepted):
- CNN-LSTM means a **1D-CNN on landmark sequences + LSTM**, not a 2D-CNN on raw frames.
- **Hands + upper-body pose** landmarks, not hands only.
- **MediaPipe Tasks API** instead of the old solutions API.
- **Server-side inference** in Flask. The phone only records and uploads clips.
- Firebase is used for auth and user data; SQLite for system/ML data.
- A feedback → dataset loop, with user consent (`shareClips` setting).
- **Gloss signs first; continuous signs (41–50) later.** Planned first step: treat each phrase as a whole class, with `SEQ_LEN=48`, `MAX_FRAMES=90` and a longer app clip of about 4 s. True continuous recognition (CTC / sliding window) is future work.

**Constraints:**
- **Laptop:** HP EliteBook x360 1030 G3 (touchscreen), Intel i5-8350U @ 1.70 GHz, **8 GB RAM**, Intel UHD 620 with no CUDA GPU, 238 GB storage, Windows (version TODO).
  - Training happens only on Colab (T4 GPU).
  - MediaPipe on the laptop gives about 10 fps.
- **No Android Studio.** The user installed:
  - Temurin JDK 17
  - Android SDK command-line tools (`<sdk>/cmdline-tools/latest/bin/sdkmanager`)
  - `platform-tools`, `platforms;android-34`, `build-tools;34.0.0`, licenses accepted, `ANDROID_HOME` set
  - Gradle 8.7, which is **not needed** because Flutter uses its wrapper
- **Still needed and not confirmed installed (TODO):** Flutter SDK, Node.js LTS, Git, Python 3.11.
- The app runs on the user's **physical Android phone** via USB debugging.
- **TensorFlow on the laptop/backend must equal Colab's version** (`labels.json` → `tf_version`; actual value TODO).
- **User preferences:** stage-by-stage, full code, explicit step-by-step instructions; correct the user if the thesis is wrong; suggest better tools if justified.
- **Thesis honesty:** report offline vs live accuracy separately; don't overclaim CNN-LSTM > LSTM; use the term "near-real-time" (target: a result within about 3 s after the sign).

---

## 7. Known issues, gotchas, things that did NOT work

### 7.1 The user changed the Colab notebook
The generated notebook was "a little bit off" with the Kaggle directory layout. The user's working version of `ml/notebooks/BIM_train_colab.ipynb` (**it may be newer in the repo; check it**):

**Cell 2: get code and clean model files**
```python
os.chdir("/content")
REPO_URL = "https://github.com/Farfarhan9/bim-sign-translator.git"
!rm -rf /content/bim-sign-translator
!git clone -q $REPO_URL /content/bim-sign-translator
os.chdir("/content/bim-sign-translator/ml")

# Remove any stale .task files so both hand and pose models download fresh
for f in glob.glob("mediapipe_models/*.task"):
    os.remove(f)

!grep -n "MODEL_URL\|MODEL_FILENAMES" bimcore/config.py bimcore/landmarks.py
```
This needs `import os, glob` earlier. The grep for `MODEL_FILENAMES` suggests **the user modified `bimcore/config.py` and/or `landmarks.py`** (probably the `.task` file naming in `ensure_models`). **TODO:** read the repo versions before editing these files.

**Cell 4b: classes are folder numbers 1–40**
```python
gloss_40 = [str(i) for i in range(1, 41)]
with open(f"{OUT}/classes.txt", "w") as fh:
    fh.write("\n".join(gloss_40) + "\n")
```

Cells 3, 4, 5, 6, 7 and 9 are as generated. **Cell 8 (TFLite) is skipped** because it errors (error not captured).

### 7.2 Label-name inconsistency (TODO, resolve first)
- `classes.txt` contains `"1"…"40"`, but the webcam test printed names (`'Mulut'`, `'Sakit Kepala'`, …).
- So either the user changed the class list or `labels.json` to sign names, or the dataset folders are named, or `webcam_clip_test.py` maps them. **Unknown.**
- **Why it matters:**
  - `--collect <label>` and `--expect <label>` must match `labels.json["classes"]` exactly (case-sensitive).
  - `backend/scripts/seed_signs.py` builds `text_ms` from the label. If the labels are numbers, the user must give a CSV (`label,text_ms,text_en`, e.g. `14,Sakit perut,Stomach ache`) and run `python scripts/seed_signs.py --csv signs.csv`.

### 7.3 Live recognition problems
- `webcam_demo.py` (sliding 2.5 s window, needs 3 identical predictions ≥ 0.6 in a row) is a **harsh, unrepresentative test**: its window mixes half-finished signs. Use `webcam_clip_test.py`, which works like the app's "Sign once".
- Live results are poor (section 5). Likely causes:
  1. The user is a new signer, while the random split mixes signers between train and test.
  2. Camera angle and framing differ from the dataset.
  3. Hands are out of frame at rest.
  4. About 10 fps on the i5.
  5. Clip length may not match the gloss duration.
- **Face-location signs are inherently confusable.** No face-mesh landmarks are used, only pose points 0–10.

### 7.4 Other gotchas
- **VIDEO-mode timestamps:** never reset `LandmarkExtractor._ts`, and create one extractor per process. It is not thread-safe; the backend wraps it in a `threading.Lock`.
- **Feature-contract changes:** any change to `config.py` (`SEQ_LEN`, dims) or to the normalisation in `features.py` requires deleting `landmarks.npz` and re-running extraction (the `raw/*.npy` cache can be kept), then retraining. **Changes to `augment()` only require retraining.**
- **Keras version mismatch:** a `.keras` file saved in Colab won't load if the laptop's TF/Keras differs. Install `tensorflow==<tf_version>`.
- **Windows:** use Python **3.11** (MediaPipe/TF wheels); 3.13 is risky.
- **Not executed anywhere yet:** the Flask, React and Flutter code. Python was compile-checked and the JSX was parsed with esbuild, but neither ran. Dart was **never compiled**. Expect minor fixes:
  - `DropdownButtonFormField(value:)` may show a deprecation warning in newer Flutter (`initialValue`).
  - `surfaceContainerHighest` needs Flutter ≥ 3.22.
- **Flutter project creation:** run `flutter create --org com.yourname.bim --platforms android --project-name bim_translator .` inside `mobile_app/`. It does **not** overwrite `lib/`. Then delete `test/widget_test.dart`.
- **Android:**
  - `android:usesCleartextTraffic="true"` is needed because the laptop server uses http.
  - `minSdk = 23`.
  - Limit Gradle RAM: `org.gradle.jvmargs=-Xmx2048m -XX:MaxMetaspaceSize=512m`.
- **Networking:** the phone and laptop must share Wi-Fi. Campus Wi-Fi may block device-to-device traffic, so use the phone hotspot. Open Windows firewall TCP 5000:
  ```
  netsh advfirewall firewall add rule name="Flask5000" dir=in action=allow protocol=TCP localport=5000
  ```
- **Orientation:** OpenCV is expected to auto-rotate phone videos using metadata. This is unverified; check when testing the app.
- **`.gitignore`** excludes secrets and big data. Never commit `kaggle.json`, `firebase-service-account.json`, `.env`, `.env.local`, `firebase_options.dart` or `google-services.json`.

---

## 8. Key code snippets

### 8.1 Model input preprocessing (shared by train and serve): `ml/bimcore/features.py`
```python
def raw_to_model_input(raw: np.ndarray) -> np.ndarray:
    """raw (n, 201 with NaNs) -> (SEQ_LEN, 201) float32. Used in train AND serve."""
    raw = trim_idle(raw)
    raw = interpolate_gaps(raw)
    return resample(normalize_sequence(raw))
```

### 8.2 New temporal-crop augmentation (inside `augment()`, before the speed change)
```python
    # temporal crop: cut up to 15% at the start and end. Live clips are never
    # trimmed as neatly as the dataset videos, so the model must tolerate it.
    if rng.random() < 0.7:
        a = rng.integers(0, int(0.15 * n) + 1)
        b = n - rng.integers(0, int(0.15 * n) + 1)
        out = resample(out[a:b], n)

    # temporal: random speed change (0.8x-1.2x) then back to SEQ_LEN
    speed = rng.uniform(0.8, 1.2)
    m = max(int(round(n * speed)), 2)
    src = np.clip(np.linspace(0, n - 1, m), 0, n - 1).round().astype(int)
    out = resample(out[src], n)
```

### 8.3 CNN-LSTM: `ml/bimcore/model.py`
```python
def build_cnn_lstm(num_classes, seq_len=SEQ_LEN, feat=FEATURE_DIM, dropout=0.3):
    reg = regularizers.l2(1e-4)
    inp = keras.Input(shape=(seq_len, feat), name="landmarks")
    x = layers.Conv1D(64, 3, padding="same", kernel_regularizer=reg)(inp)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.Conv1D(128, 3, padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(128, 3, padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="bim_cnn_lstm")
```

### 8.4 Diagnostic metric used in `diagnose_clip.py`
```python
def tip_rel_nose(x):
    """Index fingertip (hand point 8) height above the nose, in shoulder widths,
    for the more-visible hand. x = model input (T, 201), already normalised."""
    best, curve = -1, None
    for slot in (0, 1):
        s = POSE_DIM + slot * HAND_DIM
        tip_y = x[:, s + 8 * 3 + 1]
        present = np.any(x[:, s:s + HAND_DIM] != 0, axis=1)
        if present.sum() > best:
            best = present.sum()
            curve = np.where(present, x[:, NOSE * 3 + 1] - tip_y, np.nan)   # + = above nose
    return curve
```

---

## 9. Setup / run / test commands

### 9.1 Colab (training): run from `/content/bim-sign-translator/ml`
```python
OUT = '/content/drive/MyDrive/bim/data'
MODELS = '/content/drive/MyDrive/bim/models'
DATA_ROOT = '/content/dataset'
```
```bash
!pip -q install mediapipe
!kaggle datasets download -d arkuuu21/msl-medical -p $DATA_ROOT --unzip -q
!python scripts/inspect_dataset.py --root $DATA_ROOT --out $OUT
!python scripts/extract_landmarks.py --root $DATA_ROOT --classes $OUT/classes.txt --index $OUT/dataset_index.csv --out $OUT
!python scripts/train.py --data $OUT/landmarks.npz --arch cnn_lstm --out $MODELS/cnn_lstm_v2
!python scripts/evaluate.py --data $OUT/landmarks.npz --model-dir $MODELS/cnn_lstm_v2
!cd $MODELS && zip -qr /content/cnn_lstm_v2.zip cnn_lstm_v2
```

### 9.2 Laptop (Windows PowerShell): ML testing, in `ml/`
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow==<tf_version from labels.json>     # TODO: actual version
python scripts\webcam_clip_test.py --model-dir models\cnn_lstm --seconds 3
python scripts\webcam_clip_test.py --model-dir models\cnn_lstm --seconds 3 --no-flip
python scripts\webcam_clip_test.py --model-dir models\cnn_lstm --collect Gigi     # label must match labels.json
python scripts\predict_video.py --model-dir models\cnn_lstm path\to\clip.mp4
```
- Keys in `webcam_clip_test.py`: **SPACE** = countdown + record, **q** = quit.
- The landmark overlay colours are: pose = cyan-ish, left-hand slot = green, right-hand slot = orange.

### 9.3 Diagnosis (in Colab, after uploading `my_recordings` to Drive)
```bash
!python scripts/diagnose_clip.py /content/drive/MyDrive/bim/my_recordings/Gigi/<file>.mp4 \
    --expect Gigi --data $OUT/landmarks.npz --raw-dir $OUT/raw \
    --model-dir $MODELS/cnn_lstm --out /content/diag_gigi.png
```
```python
from IPython.display import Image, display
display(Image('/content/diag_gigi.png'))
```

### 9.4 Adding own recordings, then retraining
```bash
!python scripts/add_recordings.py --rec-root /content/drive/MyDrive/bim/my_recordings \
    --data $OUT/landmarks.npz --out $OUT/landmarks_plus.npz
!python scripts/train.py --data $OUT/landmarks_plus.npz --arch cnn_lstm --out $MODELS/cnn_lstm_v3
```
Note: `evaluate.py` against `landmarks_plus.npz` uses the new model's own `splits.npz`, so the test set differs from v1/v2. Compare carefully.

### 9.5 Git: push the pending changes
```powershell
git add ml/bimcore/features.py ml/scripts/webcam_clip_test.py ml/scripts/add_recordings.py ml/scripts/diagnose_clip.py
git commit -m "Temporal-crop augmentation + clip test, recordings and diagnostic tools"
git push
```

### 9.6 Later stages (from `docs/GUIDE.md`)
```powershell
# Backend (backend/)
copy .env.example .env
python scripts\seed_signs.py [--csv signs.csv]
python scripts\set_admin.py <admin email>
python run.py                                   # wait for "Model loaded: 40 classes"
curl http://localhost:5000/api/health
curl -F "video=@C:\path\clip.mp4" http://localhost:5000/api/predict

# Admin dashboard (admin-dashboard/)
npm install
copy .env.example .env.local
npm run dev                                     # http://localhost:5173

# Flutter (mobile_app/)
flutter config --android-sdk <sdk path>
flutter doctor --android-licenses
flutter create --org com.yourname.bim --platforms android --project-name bim_translator .
del test\widget_test.dart
flutter pub get
npm install -g firebase-tools
firebase login
dart pub global activate flutterfire_cli
flutterfire configure --project=<firebase project id> --platforms=android
flutter run
flutter build apk --release
```
**Firebase setup:**
- Enable Email/Password auth.
- Create Firestore in `asia-southeast1` and publish `firebase/firestore.rules`.
- Register a web app; its config goes in the dashboard's `.env.local`.
- Generate a service-account key and save it as `backend/firebase-service-account.json` (secret).

---

## 10. Open questions / missing information / assumptions

1. **TODO:** Are the class labels in `labels.json` the numbers `"1"…"40"` or sign names (`"Gigi"`, `"Mata"`, …)? Where does the number → name mapping come from? A complete mapping of all 40 (+10) classes is needed for `signs.csv`.
2. **TODO:** What exactly did the user change in `ml/bimcore/config.py` / `landmarks.py` (`MODEL_FILENAMES`)? Read the repo.
3. **TODO:** Is the latest `features.py` (temporal crop) committed and pushed? Are `add_recordings.py` and `diagnose_clip.py` in the repo?
4. **TODO:** What is the Kaggle dataset's actual folder structure (the user fixed the paths in the notebook)? Do the file names contain signer IDs? If yes, use `--group-regex` + `--split signer`.
5. **TODO:** What is the average gloss clip duration (from `dataset_index.csv`), used to choose `--seconds` and the app's `kClipDuration`?
6. **TODO:** Which TF and MediaPipe versions did Colab use (in `labels.json["tf_version"]`)? Which versions are on the laptop?
7. **TODO:** Are the Flutter SDK, Node.js, Git and Python 3.11 installed on the laptop? What is the repo path on the laptop?
8. **TODO:** What was the TFLite export error? (Low priority; it's optional.)
9. **TODO:** Has the user applied the Chapter 1 corrections? What is the thesis deadline / semester timeline? (The guide suggests about 10 weeks.)
10. **Assumption:** Windows 10/11 laptop with PowerShell.
11. **Assumption:** the Android phone model and version are unknown; need minSdk ≥ 23.

---

## 11. First action for the Act-mode agent

1. **Read, without editing:**
   - `ml/bimcore/config.py`, `ml/bimcore/landmarks.py`, `ml/bimcore/features.py`
   - `ml/scripts/webcam_clip_test.py`
   - `ml/notebooks/BIM_train_colab.ipynb`
   - `git status` / `git log -5`

   Confirm the open questions 2 and 3 (user edits, pushed state) and check how class names reach the webcam output (question 1).
2. **Report the findings to the user in 5–8 bullet lines.** Ask only what can't be found in the repo: the label mapping and the average clip duration if `dataset_index.csv` isn't local.
3. **Guide the user through Step A** in section 5, the camera-setup experiment. Give the exact commands and the setup checklist, and ask them to paste the printed `fps=… hands-in-frames=… -> [...]` lines for the before and after setups, with and without `--no-flip`.
4. Based on the results, continue with Step B (diagnosis), then C (retrain v2), then D (own recordings), checking the acceptance criteria in section 5.
5. Do not start Stages 5–8 (Firebase, backend, dashboard, app) until the user confirms live recognition is acceptable or explicitly decides to move on.
