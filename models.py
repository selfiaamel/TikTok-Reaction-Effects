"""Downloads MediaPipe model files on first use into ./models."""
import os
import sys
import urllib.request

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

MODELS = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "selfie_segmenter.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "selfie_segmenter_landscape.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
}


def ensure_model(name):
    """Return the local path of a model, downloading it first if needed."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = MODELS[name]
    tmp = path + ".part"
    print(f"[models] downloading {name} ...", flush=True)

    def hook(blocks, bsize, total):
        if total > 0:
            pct = min(100, blocks * bsize * 100 // total)
            sys.stdout.write(f"\r[models] {name}: {pct:3d}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, hook)
    os.replace(tmp, path)
    print(f"\n[models] saved {path}")
    return path


if __name__ == "__main__":
    for n in MODELS:
        ensure_model(n)
