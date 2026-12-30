# baseline.ai - The AI tennis coach

**Live: [baseline-ai.fly.dev](https://baseline-ai.fly.dev)** 

Upload a video of your groundstrokes and get specific, measured coaching feedback — then ask follow-up questions about it.

A computer-vision pipeline measures your body mechanics frame by frame, a vision model watches what the measurements can't see, and a language model turns both into coaching you can act on.

![Results page: the clip plays with the tracked skeleton drawn over the player, racket arm highlighted, next to the coach's prioritized feedback](docs/demo.gif)

**Stack** — React 19 · TypeScript · Vite · Tailwind 4 · FastAPI · Python 3.13 · MediaPipe · OpenCV · NumPy · Claude Sonnet 5 · Claude Haiku 4.5 · Gemini 3.8 Flash · LangGraph · PostgreSQL · SQLAlchemy · Alembic · Langfuse · Docker · Fly.io

---

## Features

### Analysis

**Pose tracking and swing detection.** MediaPipe extracts body landmarks from every frame. Swings are found from wrist-speed kinematics. 

**Measured mechanics.** Shoulder and hip rotation, hip–shoulder separation at contact, stance width, arm extension, swing path width and follow-through height. Distances are normalized by body scale, so measurements stay comparable across videos shot at different distances. When the torso turns too edge-on for an angle to be trusted, that metric is left out with a note rather than reported as noise.

**Video perception.** Gemini watches the clip for what pose metrics structurally can't see: knee bend, balance, contact height, spacing to the ball, split-step timing, and what you do between shots. It's given the detected contact times, so its swing numbering matches the metrics.

### Coaching

**Coaching feedback.** Claude combines both sources — measurements lead on anything numeric, observations cover the rest — and writes one to three prioritized points, each with what it noticed, why it matters, and a drill or cue.

**Video playback with skeleton overlay.** Your clip plays back with markers at each detected contact point and a per-swing breakdown. The pose the metrics were measured from is drawn over the video, frame-locked to playback, with the racket arm highlighted, so you can check the tracking yourself instead of taking the numbers on trust.

**Follow-up chat.** A LangGraph agent answers questions about the analysis, with the written feedback in context and three tools: look up a swing's metrics, look up what was observed, or re-watch a specific swing — which sends that swing's clip back to Gemini with your question attached. Conversations persist in Postgres.


### Safety and guardrails

**Upload checks.** Files are checked for type, size, codec, duration (90 s max), resolution and frame count before any work starts. A content check then samples frames for a tennis racket with an object detector, so clips that aren't tennis are turned away before any model call.

**Prompt-injection containment.** Model-written text that came from the video — Gemini's observations, tool results, the feedback in the chat — is wrapped in tags the models are told to treat as data, and defanged so it can't close its own tag.

**Chat screening.** Messages are screened by Claude Haiku; injury and off-topic questions are redirected rather than answered.

**Feedback review.** Feedback is checked against its own evidence before it reaches you, with one repair attempt if it makes unsupported claims or strays into medical advice.

**Rate limiting.** Per-client hourly limits on uploads and chat, plus a global daily cap on analyses, backed by Postgres. Client IPs are stored only as keyed hashes.

### Reliability and observability

**Job recovery.** Jobs interrupted by a restart are re-run on startup, with a retry cap for videos that keep failing, and jobs that hang are marked as failed after a timeout. Uploaded videos are purged after 7 days.

**Full tracing.** Every model call, tool call and guardrail decision is traced to Langfuse with token usage. Each analysis and its chat are grouped into one session, failed jobs are flagged as errors, the CPU stages get their own spans, and traces are tagged by environment (development or production).

---

## Running it locally

Two ways: Docker runs the same image that gets deployed, and the host setup gives you hot reload for development.

### In Docker

Fill in `backend/.env` first (`cp backend/.env.example backend/.env`), then two commands:

```bash
docker compose --profile full build
docker compose --profile full up
```

Open **http://localhost:8080** — one container serves both the API and the frontend. Postgres starts alongside it and migrations run automatically.

- The host port is 8080 rather than 8000 deliberately: Docker will otherwise bind over a host-run dev server on 8000 without any error and quietly answer in its place. Use `APP_PORT=8000 docker compose --profile full up` to match production exactly.
- The frontend is compiled into the image, so code changes need a rebuild — use the host setup below to develop.
- **On Apple Silicon the image runs emulated.** `mediapipe` publishes no linux/arm64 wheel, so the image is x86_64 only. It works — a 6-second clip analysed in about 75 seconds in testing — but pose extraction is slower than native.

### On the host

**Prerequisites:** Docker, [uv](https://docs.astral.sh/uv/), Node 22+, and `ffmpeg` on PATH (`brew install ffmpeg`).

**1. Fetch the pose model**:

```bash
mkdir -p backend/cv_spike/models
curl -fsSL -o backend/cv_spike/models/pose_landmarker_full.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
```

**2. Start Postgres:**

```bash
docker compose up -d postgres
```

**3. Backend:**

```bash
cd backend
cp .env.example .env          # fill in your API keys
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --port 8000
```

**4. Frontend**, in a second shell:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** and upload a clip of a few groundstrokes filmed from behind the baseline. Five to fifteen seconds is plenty.

## Tests

```bash
cd backend && uv run pytest
```

191 tests, no database or API keys required. Test videos are generated with ffmpeg at run time.

---

## API

| Method | Path | |
|---|---|---|
| `POST` | `/videos` | Upload a clip; returns `job_id` |
| `GET` | `/videos/{id}` | Status, current stage, feedback |
| `GET` | `/videos/{id}/swings` | Per-swing breakdown |
| `GET` | `/videos/{id}/file` | The video, with range support for seeking |
| `POST` | `/videos/{id}/chat` | Ask a follow-up question |
| `GET` | `/videos/{id}/chat` | Conversation history |
| `GET` | `/healthz` | Liveness probe |

---

## Deploying

Deployed on Fly as one app serving both the API and the built frontend, so it's same-origin and needs no CORS. A volume holds uploaded videos across releases; Postgres is external.

```bash
fly secrets set ANTHROPIC_API_KEY=... GEMINI_API_KEY=... DATABASE_URL=...   # etc.
fly deploy
```

`DATABASE_URL` is accepted in any common form — `db.py` normalises it to the driver SQLAlchemy needs.
