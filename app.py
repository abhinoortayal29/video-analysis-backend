from fastapi import FastAPI, UploadFile, File
import tempfile
import os

from inference import process_local_video

app = FastAPI(
    title="Video Sentiment API",
    version="1.0.0"
)


@app.get("/")
def health():
    return {
        "status": "running",
        "message": "Video Sentiment API is live"
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    temp_path = None

    try:
        suffix = os.path.splitext(file.filename)[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:
            content = await file.read()
            temp.write(content)
            temp_path = temp.name

        result = process_local_video(temp_path)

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