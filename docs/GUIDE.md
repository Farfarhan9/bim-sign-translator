# BIM Sign Translator: Full Build Guide (start → finish)

Follow the stages **in order**. Each stage ends with a ✅ checkpoint. Don't start
the next stage until the checkpoint works.

| Stage | What | Where | Time (approx.) |
|---|---|---|---|
| 0 | Understand the architecture & tech changes | read | 15 min |
| 1 | Install tools on the laptop | laptop | 1–2 h |
| 2 | Put the repo on GitHub | laptop | 15 min |
| 3 | Dataset → landmarks → train CNN-LSTM | Google Colab | 2–4 h |
| 4 | Test the model on the laptop (file + webcam) | laptop | 30 min |
| 5 | Create the Firebase project | browser | 30 min |
| 6 | Run the Flask backend | laptop | 30 min |
| 7 | Run the React admin dashboard | laptop | 20 min |
| 8 | Build the Flutter app on your phone | laptop + phone | 1–2 h |
| 9 | Evaluation for Objective 3 (Chapter 5) | all | ongoing |
| 10 | Later: the 10 continuous signs | Colab | later |
| 11 | Optional: demo outside your Wi-Fi | — | optional |

---

## Stage 0: Architecture & what I changed from your plan

```
 ┌──────────── Flutter app (phone) ────────────┐
 │ camera → records 2.5 s clip (.mp4)          │
 │ shows text + speaks (TTS)                   │
 │ history/favourites/settings ───────────────────►  Firebase Firestore (cloud)
 │ login/register ────────────────────────────────►  Firebase Authentication
 └───────────────┬─────────────────────────────┘
                 │ HTTP POST /api/predict (clip + Firebase ID token)
                 ▼
 ┌──────────── Flask API (laptop) ─────────────┐
 │ MediaPipe Hand + Pose landmarks (bimcore)   │
 │ → normalise → 30×201 sequence → CNN-LSTM    │
 │ SQLite: signs, extra videos, prediction     │
 │ logs (response time), feedback, model info  │
 │ firebase-admin: verify tokens, manage users │
 └───────────────▲─────────────────────────────┘
                 │ HTTP /api/admin/* (admin ID token)
 ┌───────────────┴─── React admin dashboard ───┐
 │ analytics, BIM dataset mgmt, feedback,      │
 │ recognition logs (CSV), user management     │
 └─────────────────────────────────────────────┘

 Google Colab: Kaggle dataset → MediaPipe → train → bim_model.keras + labels.json
```

**Your stack is kept** (Python, OpenCV, MediaPipe, TensorFlow/Keras, Flask,
React, SQLite, Firebase, Flutter, Colab). These are the improvements and why:

1. **CNN-LSTM = 1D-CNN + LSTM on landmarks**, not a 2D CNN on raw images. It
   trains in minutes on Colab, needs far less data, and ignores background and
   clothing. See `docs/CHAPTER1_REVIEW.md`.
2. **Hands + upper-body pose landmarks**, not hands only. Medical signs depend
   on *where* the hand is (head vs chest vs stomach).
3. **MediaPipe Tasks API** (`HandLandmarker` + `PoseLandmarker`). The old
   `mp.solutions.holistic` that most YouTube tutorials use is deprecated and
   removed in new MediaPipe versions.
4. **Recognition runs on the Flask server, not the phone.** Running MediaPipe +
   TensorFlow inside Flutter needs native Android code and is the #1 reason
   FYPs get stuck. The server uses **exactly the same `bimcore` code as
   training**, so results on the phone match results in Colab. (An endpoint
   `/api/predict/landmarks` is ready if you later move MediaPipe on-device.)
5. **Clear split between the two databases.**
   - **Firebase**: Authentication (login for app + dashboard) and **Firestore**
     for user-owned data (profile, settings, history, favourites).
   - **SQLite** (Flask): system/ML data (sign catalogue, extra training videos,
     prediction logs with response times, feedback, model versions).
   You can explain this split in Chapter 4.
6. **Real feedback loop** (your problem statement, para. 3). A user reports a
   wrong result → admin watches the clip → one click adds it, with the correct
   label, to the dataset → "Export approved videos" → retrain in Colab. Clips
   are only kept if the user switches on *Help improve recognition*, which
   gives you a privacy/ethics point.
7. **No Android Studio needed.** Your command-line SDK + JDK 17 is enough. The
   global **Gradle 8.7 is not needed**, because Flutter uses its own wrapper.
   You **still need the Flutter SDK, Node.js, Git and Python 3.11** (Stage 1).

### Repository layout
```
bim-sign-translator/
├── ml/                      # Stage 3–4: everything AI
│   ├── bimcore/             # shared code (used by training AND backend)
│   │   ├── config.py        #   SEQ_LEN=30, features=201, MediaPipe model URLs
│   │   ├── landmarks.py     #   MediaPipe Tasks extraction
│   │   ├── features.py      #   normalise / resample / augment (pure NumPy)
│   │   └── model.py         #   CNN-LSTM + LSTM baseline (Keras)
│   ├── scripts/             # inspect → extract → train → evaluate → export
│   ├── notebooks/BIM_train_colab.ipynb
│   └── requirements.txt
├── backend/                 # Stage 6: Flask API + SQLite
│   ├── app/ (routes/public.py, routes/admin.py, inference.py, models.py, auth.py…)
│   ├── scripts/seed_signs.py, scripts/set_admin.py
│   ├── model/               # ← put bim_model.keras + labels.json here
│   └── run.py
├── admin-dashboard/         # Stage 7: React (Vite)
├── mobile_app/              # Stage 8: Flutter (lib/ + pubspec.yaml)
├── firebase/firestore.rules
└── docs/GUIDE.md, docs/CHAPTER1_REVIEW.md
```

---

## Stage 1: Install tools on the laptop (Windows)

Your laptop (i5-8350U, 8 GB RAM, no GPU) is fine for this. Training happens on
Colab. Close Chrome tabs while building the Flutter app.

Install these:

| Tool | Get it | Check |
|---|---|---|
| **Git** | git-scm.com | `git --version` |
| **Python 3.11** (not 3.13) | python.org → Windows installer → tick *Add to PATH* | `py -3.11 --version` |
| **Node.js LTS** | nodejs.org | `node -v`, `npm -v` |
| **Flutter SDK** | docs.flutter.dev → Install → Windows → Android. Extract to `C:\dev\flutter` (no spaces). Add `C:\dev\flutter\bin` to PATH | `flutter --version` |
| **VS Code extensions** | Python, Flutter, Dart, ES7 React snippets | — |

You already have: JDK 17 (Temurin), Android SDK command-line tools,
`platform-tools`, `platforms;android-34`, `build-tools;34.0.0`.

Connect Flutter to your SDK (use **your** SDK path):
```powershell
flutter config --android-sdk C:\Android\sdk
flutter config --jdk-dir "C:\Program Files\Eclipse Adoptium\jdk-17.x.x-hotspot"
flutter doctor --android-licenses      # press y to all
flutter doctor -v
```
`flutter doctor` will complain that **Android Studio is not installed. Ignore
that.** Everything else under "Android toolchain" should be ✔. If it asks for
missing SDK packages, install them the same way you did before, e.g.
`sdkmanager "platforms;android-35" "build-tools;35.0.0"`. Newer Flutter
versions may want a newer platform; the error message tells you which one.

**Phone:** Settings → About phone → tap *Build number* 7× → Developer options →
enable **USB debugging**. Plug in, accept the prompt, then:
```powershell
flutter devices        # your phone should be listed
```

✅ **Checkpoint 1:** `flutter doctor` shows Flutter ✔ and Android toolchain ✔ (Android Studio ✗ is OK), and `flutter devices` lists your phone.

---

## Stage 2: Repository on GitHub

```powershell
cd C:\dev
# unzip bim-sign-translator.zip here
cd bim-sign-translator
git init
git add .
git commit -m "Project skeleton"
# create an EMPTY private repo on github.com, then:
git remote add origin https://github.com/<you>/bim-sign-translator.git
git branch -M main
git push -u origin main
```
`.gitignore` already blocks secrets (`.env`, Firebase keys, `kaggle.json`) and
big files (datasets, models).

✅ **Checkpoint 2:** the repo is visible on GitHub. If it's private, Colab cloning needs a token. Easiest is to upload the zip to Drive instead (notebook cell 2, option B).

---

## Stage 3: Train the CNN-LSTM (Google Colab)

### 3.1 Prepare
1. Create a folder in Google Drive: `MyDrive/bim/`.
2. Kaggle → your profile → **Settings → API → Create New Token**. This
   downloads `kaggle.json`. Upload it to `MyDrive/bim/`.
3. If you don't use GitHub, upload `bim-sign-translator.zip` to `MyDrive/bim/`.
4. Open `ml/notebooks/BIM_train_colab.ipynb` in Colab (File → Upload notebook).
   **Runtime → Change runtime type → T4 GPU.**

### 3.2 Run the notebook top to bottom
| Cell | Does | Script |
|---|---|---|
| 1–2 | mount Drive, get code, `pip install mediapipe` | — |
| 3 | download the dataset from Kaggle | — |
| 4 | **STAGE 1 inspect**: counts videos per class, flags long (continuous) classes | `scripts/inspect_dataset.py` |
| 4b | **you check `classes.txt` = exactly 40 gloss signs** | — |
| 5 | **STAGE 2 extract**: MediaPipe → `landmarks.npz` (resumable) | `scripts/extract_landmarks.py` |
| 6 | **STAGE 3 train**: CNN-LSTM, then LSTM baseline | `scripts/train.py` |
| 7 | **STAGE 4 evaluate**: accuracy, precision, recall, F1, confusion matrix | `scripts/evaluate.py` |
| 8 | optional TFLite export | `scripts/export_tflite.py` |
| 9 | download `cnn_lstm_model.zip` | — |

> ⚠️ **Important about labels:** the scripts assume each video sits in a folder
> named after its sign (`dataset/<sign_name>/*.mp4`). Look at the output of
> cell 3 (folder listing). If the dataset is organised differently (for
> example a CSV with labels, or one folder per signer), adapt
> `inspect_dataset.py` so the `label` column is correct. Everything after that
> reads `dataset_index.csv`.

### 3.3 What the pipeline does (write this in Chapter 3/4)
1. **Frame sampling:** up to 60 frames per video, resized to 480 px wide.
2. **Landmarks per frame:** 25 upper-body pose points + 21 points per hand, each
   (x, y, z) = **201 features**. Missing hand → empty.
3. **Cleaning:** cut idle frames with no hands at the start/end; fill short
   hand drop-outs (≤ 4 frames) by interpolation.
4. **Normalisation:** origin = midpoint of the shoulders, unit = shoulder width.
   This removes the effect of where the signer stands and how far away.
5. **Resampling:** every clip becomes exactly **30 time steps**, so the input is `(30, 201)`.
6. **Augmentation (training only):** rotation ±15°, scale, shift, jitter,
   speed change 0.8–1.2×, random hand drop-out, and **mirroring** (swap
   left/right). Mirroring makes the model work for left-handed signers and
   for both front and back cameras.
7. **Model:** Conv1D(64) → Conv1D(128) → MaxPool → Conv1D(128) → LSTM(128) →
   LSTM(64) → Dense(128) → Softmax(40). Adam, label smoothing 0.1, early
   stopping on validation accuracy.
8. **Split:** 70/15/15 stratified. If file names contain a signer ID, use
   `--group-regex` in extraction and `--split signer` in training. This is a
   **signer-independent** test, which is the most honest result and worth
   reporting.

### 3.4 If accuracy is low
- **< 60%:** look at the warnings from `extract_landmarks.py`. If many clips
  say "no hands detected", your labels or video paths are probably wrong.
- Open `most_confused.csv`. Pairs of signs that look alike are normal; discuss
  them in Chapter 5.
- Few videos per class (< 10)? Record 5–10 extra clips per weak sign yourself
  with your phone. Put them in the same `<label>/` folders, or upload them on
  the dashboard and use "Export approved videos". Then re-run cells 4–7.
- Try `--epochs 500`, or `SEQ_LEN = 40` in `bimcore/config.py`. If you change
  `config.py`, delete `landmarks.npz` but **keep `raw/`** so MediaPipe doesn't
  re-run.

✅ **Checkpoint 3:** `MyDrive/bim/models/cnn_lstm/` contains `bim_model.keras`, `labels.json`, `eval_metrics.json`, `confusion_matrix.png`, `history.png`. Note the TF version printed in cell 1.

---

## Stage 4: Test the model on your laptop

```powershell
cd C:\dev\bim-sign-translator\ml
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow==<the tf_version inside labels.json>   # MUST match Colab
```
Unzip the downloaded model to `ml\models\` (so you have `ml\models\cnn_lstm\bim_model.keras`), then:
```powershell
python scripts\predict_video.py --model-dir models\cnn_lstm  C:\path\to\some_test_clip.mp4
python scripts\webcam_demo.py  --model-dir models\cnn_lstm   # press q to quit
```
The first run downloads the two MediaPipe `.task` files (~13 MB) into `ml/mediapipe_models/`.

✅ **Checkpoint 4:** the correct sign is in the top 3 for test clips, and the webcam demo reacts when you sign.

---

## Stage 5: Firebase project

1. console.firebase.google.com → **Add project** → name `bim-translator`. Analytics can stay off.
2. **Build → Authentication → Get started → Email/Password → Enable.**
3. **Build → Firestore Database → Create database** → location
   **asia-southeast1 (Singapore)** → *production mode*. Then go to the
   **Rules** tab, paste `firebase/firestore.rules` and click **Publish**.
4. **Project settings (⚙) → General → Your apps → Web (</>)** → register
   "admin-dashboard". Copy `apiKey`, `authDomain`, `projectId` and `appId`
   (used in Stage 7).
5. **Project settings → Service accounts → Generate new private key.** Save it
   as `backend/firebase-service-account.json`. This file is secret and
   git-ignored.
6. The Android app is registered automatically by `flutterfire configure` in Stage 8.

The free Spark plan is enough.

✅ **Checkpoint 5:** Email/Password is enabled, Firestore is created with your rules, and you have the service-account JSON and the web config values.

---

## Stage 6: Flask backend

```powershell
cd C:\dev\bim-sign-translator\backend
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow==<same version as Colab>
copy .env.example .env
```
1. Copy `bim_model.keras`, `labels.json` and `eval_metrics.json` from Colab into `backend\model\`.
2. Fill the sign catalogue (Malay/English text for each class):
   ```powershell
   python scripts\seed_signs.py
   ```
   You can edit the texts later in the dashboard, or prepare a CSV (see
   `signs_template.csv`) and run `python scripts\seed_signs.py --csv signs.csv`.
3. Start the server:
   ```powershell
   python run.py
   ```
   Wait for `Model loaded: 40 classes`.
4. Test it from a **second** terminal:
   ```powershell
   curl http://localhost:5000/api/health
   curl -F "video=@C:\path\to\clip.mp4" http://localhost:5000/api/predict
   ```
5. **Let the phone reach the laptop:**
   - `ipconfig` → note the **Wi-Fi IPv4 address** (e.g. `192.168.1.23`).
   - The first time `python run.py` starts, Windows asks about the firewall.
     Allow **Private networks**. Or run this in an admin PowerShell:
     `netsh advfirewall firewall add rule name="Flask5000" dir=in action=allow protocol=TCP localport=5000`
   - On the phone's browser open `http://192.168.1.23:5000/api/health`. You should see JSON.
   - Campus Wi-Fi often blocks device-to-device traffic. If so, turn on your
     **phone's hotspot** and connect the laptop to it.

> Early testing without Firebase: set `AUTH_DISABLED=1` in `.env`. Every
> request is then treated as an admin. **Set it back to 0 afterwards.**

API summary (put this table in Chapter 4):

| Method | Endpoint | Used by | Purpose |
|---|---|---|---|
| GET | `/api/health` | app | server + model status |
| GET | `/api/signs` | app | sign list with Malay/English text |
| POST | `/api/predict` | app | clip → sign, confidence, top-3, timings |
| POST | `/api/feedback` | app | report wrong translation |
| GET | `/api/admin/stats` | dashboard | analytics |
| GET | `/api/admin/predictions` | dashboard | recognition logs |
| GET/POST/PUT/DELETE | `/api/admin/signs[/<id>]` | dashboard | BIM dataset management |
| GET/POST | `/api/admin/signs/<id>/videos` | dashboard | extra training videos |
| GET | `/api/admin/dataset/export` | dashboard | zip for retraining |
| GET/PATCH | `/api/admin/feedback[/<id>]` | dashboard | review reports |
| POST | `/api/admin/feedback/<id>/add-to-dataset` | dashboard | feedback → training data |
| GET/PATCH/DELETE | `/api/admin/users[/<uid>]` | dashboard | user management |

✅ **Checkpoint 6:** `/api/health` shows `"model_loaded": true` when opened in the phone's browser.

---

## Stage 7: React admin dashboard

```powershell
cd C:\dev\bim-sign-translator\admin-dashboard
npm install
copy .env.example .env.local     # paste the Firebase web config values from Stage 5.4
npm run dev                      # opens http://localhost:5173
```
Make yourself an admin:
1. Create your admin account. Either register in the mobile app (Stage 8), or
   go to Firebase console → Authentication → **Add user**.
2. In the backend folder (with the venv active), run
   `python scripts\set_admin.py your@email.com`.
3. Log in to the dashboard. If it says "not an administrator", sign out and in again.

Pages: **Dashboard** (users, recognitions, average response time, charts, model
metrics) · **BIM Dataset** (edit Malay/English text, activate/deactivate signs,
upload/approve videos, export zip) · **Feedback** · **Recognition Logs** (CSV
export) · **Users** (disable, make admin, delete).

✅ **Checkpoint 7:** you can log in, see the 40 signs, and change a sign's Malay text.

---

## Stage 8: Flutter mobile app (on your phone)

### 8.1 Generate the Android project around the provided code
```powershell
cd C:\dev\bim-sign-translator\mobile_app
flutter create --org com.yourname.bim --platforms android --project-name bim_translator .
del test\widget_test.dart          # the generated test refers to a demo app that no longer exists
flutter pub get
```
`flutter create .` only adds the missing files (the `android/` folder etc.). It
does **not** overwrite `lib/` or `pubspec.yaml`.

### 8.2 Connect Firebase (generates `lib/firebase_options.dart`)
```powershell
npm install -g firebase-tools
firebase login
dart pub global activate flutterfire_cli
# add  %LOCALAPPDATA%\Pub\Cache\bin  to PATH, then reopen the terminal
flutterfire configure --project=<your-firebase-project-id> --platforms=android
```

### 8.3 Android tweaks
Follow `mobile_app/android_snippets/README.md`:
- camera + internet permissions and `usesCleartextTraffic` in `AndroidManifest.xml`
- `minSdk = 23`
- limit Gradle RAM in `android/gradle.properties` (important on 8 GB)

### 8.4 Point the app at your laptop
Edit `lib/config.dart` → `kDefaultServerUrl = 'http://<laptop-ip>:5000'`. You
can also change it later in the app: **Profile → Server address → Save & test.**

### 8.5 Run
```powershell
flutter run            # first build: 10–20 min on this laptop; later builds are much faster
```
In VS Code you can also press F5 with the phone selected (bottom-right).
`r` = hot reload, `R` = hot restart.

To build an APK to install on other testers' phones (for usability testing):
```powershell
flutter build apk --release
# → build\app\outputs\flutter-apk\app-release.apk
```

App modules → files (for Chapter 4/5):

| Module | Files |
|---|---|
| Real-Time Recognition & Conversion | `screens/recognize_screen.dart`, `services/api_service.dart` |
| Language Output | `services/tts_service.dart`, result panel in `recognize_screen.dart` |
| Recognition History & Favorites | `screens/history_screen.dart`, `services/history_service.dart` |
| User Profile & Personalization | `screens/profile_screen.dart`, `services/settings_service.dart`, register/login |
| System Analytics & Feedback | `widgets/feedback_sheet.dart` + backend `PredictionLog`/`Feedback` + dashboard |
| Administrator Management | dashboard `Users.jsx` + backend `routes/admin.py` |
| BIM Dataset Management | dashboard `Signs.jsx` + backend `Sign`/`SignVideo` |

✅ **Checkpoint 8:** register in the app, tap **Sign once**, sign in front of the camera, and the text appears and is spoken. It shows up in History and in the dashboard's Recognition Logs.

---

## Stage 9: Evaluation for Objective 3 (Chapter 5 material)

1. **Recognition performance (offline):** use `eval_metrics.json`,
   `eval_report.txt` and `confusion_matrix.png` for both the CNN-LSTM and the
   LSTM baseline. Make a table comparing accuracy, macro precision/recall/F1
   and top-3 accuracy. Discuss the `most_confused.csv` pairs.
2. **Real-world accuracy (live):** have 5–10 people perform each sign 3× in
   the app. Note correct/incorrect. This is usually lower than offline
   accuracy; explain why (different signers, lighting, camera angle).
3. **Response time:** dashboard → Recognition Logs → **Export CSV**. Report the
   mean, median and 95th percentile of `total_ms`, split into `landmark_ms`
   (MediaPipe) and `model_ms` (CNN-LSTM). Add the 2.5 s recording time for the
   user-perceived latency.
4. **Usability:** the standard **SUS (System Usability Scale)** questionnaire
   (10 questions, score 0–100, > 68 = above average) with target users. Use a
   Google Form, and if possible include deaf/hard-of-hearing participants
   (e.g. via a deaf association) plus hearing users.
5. **Functional testing:** a test-case table per module (input, expected,
   actual, pass/fail).

---

## Stage 10: Later: the 10 continuous signs

**Step A: easy, do this first.** Treat each of the 10 continuous phrases as
one more **class** (a whole-phrase sign). Add their folder names to
`classes.txt`, set `SEQ_LEN = 48` and `MAX_FRAMES = 90` in `bimcore/config.py`
(phrases are longer), re-run notebook cells 5–7, and add the signs in the
dashboard with `sign_type = continuous`. Increase `kClipDuration` in the app to
~4 s for phrase mode. No architecture change is needed.

**Step B: true continuous recognition (future work).** This means recognising
a *sequence* of glosses in one long video. The usual approaches are:
1. a sliding window over the stream using the isolated model plus smoothing,
   which can be built quickly from `webcam_demo.py`; or
2. a CNN-BiLSTM trained with **CTC loss** on sentence videos labelled with gloss
   sequences. This needs gloss-level annotations of the continuous videos.

Mention Step B as future work in Chapter 6 unless you have time.

---

## Stage 11: Optional: demo outside your Wi-Fi

- **Quickest:** keep the server on the laptop and expose it with a tunnel
  (e.g. ngrok or Cloudflare Tunnel). This gives an `https://…` URL; put it in
  Profile → Server address.
- **Hosting:** a small cloud VM (≥ 2 GB RAM because of TensorFlow + MediaPipe).
  Run Flask with `waitress` or `gunicorn` instead of `python run.py`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `model_loaded: false` | Check `backend/model/` has both files, and that the TensorFlow version equals Colab's. Read the `model_error` field. |
| Keras load error "Unrecognized keyword / layer" | TF/Keras version mismatch → `pip install tensorflow==<Colab version>` |
| `AttributeError: mediapipe has no attribute solutions` | You copied tutorial code; this repo uses the Tasks API. Use `bimcore/landmarks.py`. |
| Phone: "Cannot reach server" | Same Wi-Fi? Firewall rule? Correct IP? Open `http://IP:5000/api/health` in the phone browser. Campus Wi-Fi → use the phone hotspot. |
| Phone: `CLEARTEXT communication not permitted` | Add `android:usesCleartextTraffic="true"` (see android_snippets). |
| Gradle build out of memory / very slow | `gradle.properties` limits, close Chrome, `flutter clean` then rebuild. |
| `minSdkVersion 21 cannot be smaller than 23` | Set `minSdk = 23` in `android/app/build.gradle(.kts)`. |
| Firestore `PERMISSION_DENIED` | Rules not published, or not logged in. |
| Dashboard shows "Admin only" | Run `set_admin.py`, then sign out and in again. |
| Every prediction is "no_hands" | Upper body + both hands must be visible; good light; phone ~1–1.5 m away. |
| Always the same wrong sign | Video orientation: compare the phone clip with the training videos. Mirroring augmentation should cover left/right, but upside-down/rotated clips won't work. Save a clip (enable sharing) and check it in Feedback. |

---

## Suggested timeline (adjust to your semester)

| Week | Work |
|---|---|
| 1 | Stages 1–2, read the dataset, fix Chapter 1 |
| 2–3 | Stage 3–4: train, tune, baseline comparison |
| 4 | Stages 5–6: Firebase + backend |
| 5 | Stage 7: dashboard |
| 6–7 | Stage 8: mobile app |
| 8 | Integration testing, bug fixing |
| 9–10 | Stage 9 evaluation with users, write Chapter 5 |
| later | Stage 10 continuous signs |
