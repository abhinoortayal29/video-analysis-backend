import torch
from models import MultimodalSentimentModel
import os
import cv2
import numpy as np
import subprocess
import torchaudio
import whisper
from transformers import AutoTokenizer
import sys
import json
import tempfile
import uuid


EMOTION_MAP = {0: "anger", 1: "disgust", 2: "fear",
               3: "joy", 4: "neutral", 5: "sadness", 6: "surprise"}
SENTIMENT_MAP = {0: "negative", 1: "neutral", 2: "positive"}

def install_ffmpeg():
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            check=True,
            capture_output=True
        )
        print("FFmpeg found")
        return True
    except:
        print("FFmpeg not found")
        return False

def get_model():
    global MODEL_DICT

    if MODEL_DICT is None:
        print("Loading model for first request...")
        MODEL_DICT = model_fn(".")

    return MODEL_DICT
class VideoProcessor:
    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []

        try:
            if not cap.isOpened():
                raise ValueError(f"Video not found: {video_path}")

            # Try and read first frame to validate video
            ret, frame = cap.read()
            if not ret or frame is None:
                raise ValueError(f"Video not found: {video_path}")

            # Reset index to not skip first frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            while len(frames) < 30 and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (224, 224))
                frame = frame / 255.0
                frames.append(frame)

        except Exception as e:
            raise ValueError(f"Video error: {str(e)}")
        finally:
            cap.release()

        if (len(frames) == 0):
            raise ValueError("No frames could be extracted")

        # Pad or truncate frames
        if len(frames) < 30:
            frames += [np.zeros_like(frames[0])] * (30 - len(frames))
        else:
            frames = frames[:30]

        # Before permute: [frames, height, width, channels]
        # After permute: [frames, channels, height, width]
        return torch.FloatTensor(np.array(frames)).permute(0, 3, 1, 2)


class AudioProcessor:
    def extract_features(self, media_path, max_length=300,
                         start_time=None, end_time=None):
        # Works for mp4/webm/mov/ogg/etc. Never derive the wav name by
        # replacing '.mp4' (that breaks browser webm chunks and can
        # overwrite the input). Use a unique temp wav instead.
        fd, audio_path = tempfile.mkstemp(suffix='.wav')
        os.close(fd)

        try:
            command = ['ffmpeg', '-y', '-i', media_path]
            if start_time is not None:
                command += ['-ss', str(start_time)]
            if end_time is not None:
                command += ['-to', str(end_time)]
            command += [
                '-vn',
                '-acodec', 'pcm_s16le',
                '-ar', '16000',
                '-ac', '1',
                audio_path
            ]
            subprocess.run(
                command, check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            waveform, sample_rate = torchaudio.load(audio_path)

            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)

            mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000,
                n_mels=64,
                n_fft=1024,
                hop_length=512
            )

            mel_spec = mel_spectrogram(waveform)

            # Normalize
            mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-6)

            if mel_spec.size(2) < max_length:
                padding = max_length - mel_spec.size(2)
                mel_spec = torch.nn.functional.pad(mel_spec, (0, padding))
            else:
                mel_spec = mel_spec[:, :, :max_length]

            return mel_spec

        except subprocess.CalledProcessError as e:
            raise ValueError(f"Audio extraction error: {str(e)}")
        except Exception as e:
            raise ValueError(f"Audio error: {str(e)}")
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)


class VideoUtteranceProcessor:
    def __init__(self):
        self.video_processor = VideoProcessor()
        self.audio_processor = AudioProcessor()

    def extract_segment(self, video_path, start_time, end_time, temp_dir="/tmp"):
        os.makedirs(temp_dir, exist_ok=True)
        segment_path = os.path.join(
            temp_dir,
            f"segment_{start_time}_{end_time}_{uuid.uuid4().hex}.mp4")

        subprocess.run([
            "ffmpeg", "-i", video_path,
            "-ss", str(start_time),
            "-to", str(end_time),
            "-c:v", "libx264",
            "-c:a", "aac",
            "-y",
            segment_path
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if not os.path.exists(segment_path) or os.path.getsize(segment_path) == 0:
            raise ValueError("Segment extraction failed: " + segment_path)

        return segment_path


# def download_from_s3(s3_uri):
#     s3_client = boto3.client("s3")
#     bucket = s3_uri.split("/")[2]
#     key = "/".join(s3_uri.split("/")[3:])

#     with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
#         s3_client.download_file(bucket, key, temp_file.name)
#         return temp_file.name


# def input_fn(request_body, request_content_type):
#     if request_content_type == "application/json":
#         input_data = json.loads(request_body)
#         s3_uri = input_data['video_path']
#         local_path = download_from_s3(s3_uri)
#         return {"video_path": local_path}
#     raise ValueError(f"Unsupported content type: {request_content_type}")


# def output_fn(prediction, response_content_type):
    # if response_content_type == "application/json":
    #     return json.dumps(prediction)
    # raise ValueError(f"Unsupported content type: {response_content_type}")


def model_fn(model_dir):
    # Load the model for inference
    if not install_ffmpeg():
        raise RuntimeError(
            "FFmpeg installation failed - required for inference")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalSentimentModel().to(device)

    model_path = os.path.join(model_dir, 'model.pth')
    if not os.path.exists(model_path):
        model_path = os.path.join(model_dir, "model", 'model.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                "Model file not found in path " + model_path)

    print("Loading model from path: " + model_path)
    model.load_state_dict(torch.load(
        model_path, map_location=device, weights_only=True))
    model.eval()

    return {
        'model': model,
        'tokenizer': AutoTokenizer.from_pretrained('bert-base-uncased'),
        'transcriber': whisper.load_model(
            "base",
            device="cpu" if device.type == "cpu" else device,
        ),
        'device': device
    }

# Load everything once when app starts
MODEL_DICT = None

def predict_fn(input_data, model_dict):
    model = model_dict['model']
    tokenizer = model_dict['tokenizer']
    device = model_dict['device']
    video_path = input_data['video_path']

    result = model_dict['transcriber'].transcribe(
        video_path, word_timestamps=True)

    utterance_processor = VideoUtteranceProcessor()
    predictions = []

    for segment in result["segments"]:
        segment_path = None
        try:
            segment_path = utterance_processor.extract_segment(
                video_path,
                segment["start"],
                segment["end"]
            )

            video_frames = utterance_processor.video_processor.process_video(
                segment_path)
            audio_features = utterance_processor.audio_processor.extract_features(
                segment_path)
            text_inputs = tokenizer(
                segment["text"],
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

            # Move to device
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            video_frames = video_frames.unsqueeze(0).to(device)
            audio_features = audio_features.unsqueeze(0).to(device)

            # Get predictions
            with torch.inference_mode():
                outputs = model(text_inputs, video_frames, audio_features)
                emotion_probs = torch.softmax(outputs["emotions"], dim=1)[0]
                sentiment_probs = torch.softmax(
                    outputs["sentiments"], dim=1)[0]

                emotion_values, emotion_indices = torch.topk(emotion_probs, 3)
                sentiment_values, sentiment_indices = torch.topk(
                    sentiment_probs, 3)

            predictions.append({
                "start_time": segment["start"],
                "end_time": segment["end"],
                "text": segment["text"],
                "emotions": [
                    {"label": EMOTION_MAP[idx.item()], "confidence": conf.item()} for idx, conf in zip(emotion_indices, emotion_values)
                ],
                "sentiments": [
                    {"label": SENTIMENT_MAP[idx.item()], "confidence": conf.item()} for idx, conf in zip(sentiment_indices, sentiment_values)
                ]
            })

        except Exception as e:
            print("Segment failed inference: " + str(e))

        finally:
            # Cleanup
            if segment_path and os.path.exists(segment_path):
                os.remove(segment_path)
    return {"utterances": predictions}


def process_local_video(video_path):
    

    input_data = {'video_path': video_path}

    predictions = predict_fn(
    input_data,
    get_model()
)
    
    return predictions




def _predict_utterance(model_dict, text, video_frames, audio_features,
                       start_time, end_time):
    """Run one utterance through the existing fusion model.

    video_frames: [30, 3, 224, 224]; audio_features: [1, 64, 300].
    """
    model = model_dict['model']
    tokenizer = model_dict['tokenizer']
    device = model_dict['device']

    text_inputs = tokenizer(
        text or "",
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    video_frames = video_frames.unsqueeze(0).to(device)
    audio_features = audio_features.unsqueeze(0).to(device)

    with torch.inference_mode():
        outputs = model(text_inputs, video_frames, audio_features)
        emotion_probs = torch.softmax(outputs["emotions"], dim=1)[0]
        sentiment_probs = torch.softmax(outputs["sentiments"], dim=1)[0]
        emotion_values, emotion_indices = torch.topk(emotion_probs, 3)
        sentiment_values, sentiment_indices = torch.topk(sentiment_probs, 3)

    return {
        "start_time": start_time,
        "end_time": end_time,
        "text": text,
        "emotions": [
            {"label": EMOTION_MAP[idx.item()], "confidence": conf.item()}
            for idx, conf in zip(emotion_indices, emotion_values)
        ],
        "sentiments": [
            {"label": SENTIMENT_MAP[idx.item()], "confidence": conf.item()}
            for idx, conf in zip(sentiment_indices, sentiment_values)
        ],
    }


def process_local_audio(audio_path):
    """Mic-only (audio + text) testing path.

    Whisper supplies the text and the audio encoder supplies voice
    features. The video branch receives blank frames in the exact shape
    it expects ([30, 3, 224, 224]), because the trained model always
    takes three modalities. Accuracy in this mode is unknown and must
    not be presented as equal to the full multimodal pipeline.
    """
    model_dict = get_model()
    result = model_dict['transcriber'].transcribe(
        audio_path, word_timestamps=True)

    segments = result.get("segments") or []
    if not segments and (result.get("text") or "").strip():
        segments = [{
            "start": 0.0,
            "end": 0.0,
            "text": result["text"].strip(),
        }]

    audio_processor = AudioProcessor()
    blank_video = torch.zeros(30, 3, 224, 224)
    predictions = []

    for segment in segments:
        try:
            # Trim to the utterance when Whisper gave real timestamps.
            if segment["end"] > segment["start"]:
                audio_features = audio_processor.extract_features(
                    audio_path,
                    start_time=segment["start"],
                    end_time=segment["end"],
                )
            else:
                audio_features = audio_processor.extract_features(audio_path)

            predictions.append(_predict_utterance(
                model_dict,
                segment["text"],
                blank_video,
                audio_features,
                segment["start"],
                segment["end"],
            ))
        except Exception as e:
            print("Audio segment failed inference: " + str(e))

    return {"utterances": predictions}


def process_local_live(media_path, mode):
    if mode == "camera":
        return process_local_video(media_path)
    if mode == "mic":
        return process_local_audio(media_path)
    raise ValueError("mode must be 'camera' or 'mic'")
