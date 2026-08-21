# AI Clipper – Local Web App

Turn long videos into short-form 9:16 clips with captions.

## Architecture

- **Frontend**: Next.js 14 + TypeScript + Tailwind (`frontend/`)
- **Backend**: FastAPI wrapping the existing Python pipeline (`backend/api.py`)
- **Engine**: same providers as CLI (`providers/`, `pipeline/`)

## Setup

```bash
# Dependencies (once)
pip3 install fastapi uvicorn python-multipart aiofiles faster-whisper pydantic
cd frontend && npm install && cd ..

# Terminal 1 – API
cd /path/to/poc
PYTHONPATH=. uvicorn backend.api:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 – UI
cd frontend
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run dev
```

Open http://localhost:3000

## CLI (still works)

```bash
python3 run_clipper.py video.mp4 --top 5 --captions both
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | /jobs | Upload video, start job |
| GET | /jobs/{id} | Full job status + clips |
| GET | /jobs/{id}/progress | Lightweight progress |
| GET | /jobs/{id}/clips | Clip list |
| GET | /jobs/{id}/clips/{file} | Stream/download clip |
| GET | /jobs/{id}/download-all | ZIP of all clips |
| GET | /health | Health check |
