from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
import os
import tempfile

from inference import process_local_live, process_local_video

app = FastAPI(
    title="Video Sentiment API",
    version="1.1.0-live-testing"
)

# Testing deployment only. Set CORS_ORIGINS to a comma-separated list of
# the separate frontend origin(s) in production; default "*" is for the
# isolated live-testing deployment. No credentials are used.
_cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {
        "status": "running",
        "message": "Video Sentiment API is live",
        "live_testing": True,
    }


async def _save_upload(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename or "")[1].lower()
    if not suffix:
        suffix = ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        content = await file.read()
        temp.write(content)
        return temp.name


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    temp_path = None

    try:
        temp_path = await _save_upload(file)
        result = await run_in_threadpool(process_local_video, temp_path)

        return {
            "success": True,
            "data": result
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/analyze-live")
async def analyze_live(
    file: UploadFile = File(...),
    mode: str = Form(...),
):
    """Live testing chunks.

    mode=camera: mic + camera chunk through the full multimodal pipeline.
    mode=mic: mic-only audio+text testing path (blank video input;
    accuracy unknown, not equal to the full multimodal model).
    """
    temp_path = None
    normalized_mode = (mode or "").strip().lower()

    if normalized_mode not in ("camera", "mic"):
        return {
            "success": False,
            "mode": normalized_mode,
            "error": "mode must be 'camera' or 'mic'",
        }

    try:
        temp_path = await _save_upload(file)
        result = await run_in_threadpool(
            process_local_live, temp_path, normalized_mode
        )

        return {
            "success": True,
            "mode": normalized_mode,
            "data": result,
        }

    except Exception as e:
        return {
            "success": False,
            "mode": normalized_mode,
            "error": str(e),
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
