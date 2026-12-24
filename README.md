# KRA RaceIQ — Korean Horse Racing Prediction System

ML-powered Win & Top-3 probability prediction system and bilingual (English / 한국어) web dashboard for all four Korea Racing Authority (한국마사회, KRA) racecourses:
- **Seoul (서울)** — `meet=1`
- **Jeju (제주)** — `meet=2`
- **Busan-Gyeongnam (부경)** — `meet=3`
- **Yeongcheon (영천)** — `meet=4`

## Features
- **All 16 Korean Handicapping Factors**: 말혈통 (Bloodline/Sire), 기수 (Jockey), 훈련상태 (Training Fitness), 선행·선입·추입 전개 분석 (Pace Scenario), 날씨 (Weather), 주로 상태 (Track Condition), 함수율 (Moisture %), 출발 게이트이점 (Gate Bias), 단거리·중거리·장거리 (Sprint/Middle/Long), 휴양마 (Layoff Horse), 배당 (Odds/EV), and 서울·부산·제주·영천 주로 특성 (Track Characteristics).
- **Continuous Real-Data Learning**: Syncs real KRA results (`API214_1`) into SQLite, retrains automatically, and loads real upcoming race days (`API26_2`) so finished races immediately improve next week's predictions.
- **Full Korean / English Toggle**: One-click `🌐 한국어` / `🌐 English` button in the header.

---

## Share Online as a Live Website (Free Cloud Hosting)

### Option A: Deploy to Render (Recommended — 3 minutes)
1. Push the `kra-predictor` folder to a **GitHub** repository (`.gitignore` already excludes `.venv/` and local keys).
2. Go to [render.com](https://render.com) → **New +** → **Blueprint** (or **Web Service** using Docker) and connect your GitHub repo.
3. Render reads `render.yaml` automatically and asks for **`KRA_API_KEY`** — paste your `data.go.kr` Service Key.
4. Click **Apply / Deploy**.
   - On startup, `AUTO_SYNC_ON_START=true` automatically syncs the last 90 days of real KRA results, trains the model on real data, loads the next KRA race day, and keeps auto-syncing every 30 minutes!
5. Share the live `https://<your-app>.onrender.com` URL with anyone (works on phone & PC).

### Option B: Deploy to Railway or Fly.io
- Both auto-detect the included `Dockerfile`. Set environment variables:
  - `KRA_API_KEY=<your data.go.kr key>`
  - `AUTO_SYNC_ON_START=true`
  - `AUTO_SYNC_DEFAULT_ENABLED=true`

---

## Run Locally (Windows)

```powershell
cd kra-predictor
.\.venv\Scripts\uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser.
