"""Flask web server: serves the website and runs both PyTorch models.

Usage:  python src/app.py      then open http://127.0.0.1:5000

API
    GET  /api/status    which models are trained and loaded
    GET  /api/metrics   models/metrics.json (written by evaluate.py)
    GET  /api/sample    a random real EMNIST test image (?letter=K for one letter)
    GET  /api/mistakes  misclassified test images (written by evaluate.py)
    GET  /report.txt    the full classification report
    POST /api/predict   {"image": <data URL>, "source": "draw" | "photo"}, {"sample": <index>}
                        or {"pixels": <base64 28x28 uint8>}
"""
import base64
import io
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from models import MODEL_NAMES, MODELS_DIR, ROOT, checkpoint_path, load_checkpoint
from preprocess import preprocess

WEB_DIR = ROOT / 'website'
torch.set_num_threads(2)
app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path='')
app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024

_models, _mtimes = {}, {}


def get_models():
    """Load checkpoints, reloading any that changed on disk (e.g. after re-training)."""
    for mid in MODEL_NAMES:
        path = checkpoint_path(mid)
        if not path.exists():
            _models.pop(mid, None)
            continue
        mtime = path.stat().st_mtime
        if _mtimes.get(mid) != mtime:
            try:
                _models[mid] = load_checkpoint(mid)[0]
                _mtimes[mid] = mtime
                print(f'Loaded {path.name}')
            except Exception as e:   # e.g. file still being written by train.py
                print(f'Could not load {path.name}: {e}')
    return _models


def read_json(name):
    path = MODELS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


@app.get('/')
def index():
    return send_from_directory(WEB_DIR, 'index.html')


@app.get('/api/status')
def status():
    models = get_models()
    samples = read_json('samples.json')
    return jsonify({'models': {mid: mid in models for mid in MODEL_NAMES},
                    'metrics': (MODELS_DIR / 'metrics.json').exists(),
                    'mistakes': (MODELS_DIR / 'mistakes.json').exists(),
                    'samples': len(samples) if samples else 0})


@app.get('/api/metrics')
def metrics():
    m = read_json('metrics.json')
    return jsonify(m) if m else (jsonify({'error': 'metrics.json not found, run python src/evaluate.py'}), 404)


@app.get('/report.txt')
def report():
    if not (MODELS_DIR / 'report.txt').exists():
        return jsonify({'error': 'report.txt not found, run python src/evaluate.py'}), 404
    return send_from_directory(MODELS_DIR, 'report.txt', mimetype='text/plain', as_attachment=True,
                               download_name='classification_report.txt')


@app.get('/api/mistakes')
def mistakes():
    m = read_json('mistakes.json')
    return jsonify(m) if m else (jsonify({'error': 'mistakes.json not found, run python src/evaluate.py'}), 404)


@app.get('/api/sample')
def sample():
    """A random test image; ?letter=K restricts it to one letter."""
    samples = read_json('samples.json')
    if not samples:
        return jsonify({'error': 'samples.json not found, run python src/evaluate.py'}), 404
    pool = list(range(len(samples)))
    letter = request.args.get('letter', '').upper()
    if len(letter) == 1 and 'A' <= letter <= 'Z':
        pool = [i for i in pool if samples[i]['label'] == ord(letter) - 65] or pool
    i = random.choice(pool)
    return jsonify({'index': i, **samples[i]})


@app.errorhandler(413)
def too_large(_):
    return jsonify({'error': 'The image is too large (limit 15 MB).'}), 413


@app.post('/api/predict')
def predict():
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return jsonify({'error': 'Invalid request.'}), 400
    if not get_models():
        return jsonify({'error': 'No trained models found. Run python src/train.py first.'}), 503
    if 'sample' in body:
        samples = read_json('samples.json') or []
        try:
            s = samples[int(body['sample'])]
        except (ValueError, TypeError, IndexError):
            return jsonify({'error': 'Unknown sample.'}), 400
        x = np.frombuffer(base64.b64decode(s['pixels']), np.uint8).reshape(28, 28).astype(np.float32) / 255
    elif 'pixels' in body:   # a 28x28 test image from the error-analysis gallery
        try:
            x = np.frombuffer(base64.b64decode(body['pixels']), np.uint8).reshape(28, 28).astype(np.float32) / 255
        except Exception:
            return jsonify({'error': 'Invalid pixels.'}), 400
    else:
        try:
            raw = base64.b64decode(str(body.get('image', '')).split(',', 1)[-1])
            img = Image.open(io.BytesIO(raw))
            img.load()
        except Exception:
            return jsonify({'error': 'Could not read the image. Use a PNG or JPG file.'}), 400
        x = preprocess(img, is_photo=body.get('source') == 'photo')
        if x is None:
            return jsonify({'error': 'No letter found in this image. Try a closer crop with more contrast.'})

    tensor = torch.from_numpy(x).float().view(1, 1, 28, 28)
    results = {}
    with torch.inference_mode():
        for mid, model in get_models().items():
            t0 = time.perf_counter()
            probs = F.softmax(model(tensor), dim=1)[0]
            results[mid] = {'probs': [round(float(p), 6) for p in probs], 'ms': (time.perf_counter() - t0) * 1000}
    pixels = base64.b64encode((np.clip(x, 0, 1) * 255).round().astype(np.uint8).tobytes()).decode()
    return jsonify({'input': pixels, 'results': results})


if __name__ == '__main__':
    get_models()
    print('\n  Website running at  http://127.0.0.1:5000  (Ctrl+C to stop)\n')
    app.run(host='127.0.0.1', port=5000, debug=False)
