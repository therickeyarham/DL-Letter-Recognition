# Handwritten Letter Recognition
**A comparison of a custom CNN and a transfer-learning model (MobileNetV2) on EMNIST Letters**

Deep Learning Lab project, BS Computer Science
Team: Sana Waseem, Kashif Tariq, Arham Zahid, Hammad Tahir. Supervisor: Sir Hassan Abbas

All code is Python and runs in VS Code: training, evaluation and the Flask web server.

## Project structure
```
DL_Letter_Recognition/
├── src/
│   ├── models.py       custom CNN + MobileNetV2 transfer-learning model
│   ├── data.py         EMNIST loading, orientation fix, train/val split, augmentation
│   ├── preprocess.py   turns a drawing or photo into an EMNIST-style 28×28 input
│   ├── train.py        trains both models, then evaluates them
│   ├── evaluate.py     test-set metrics, confusion matrices, plots, website data
│   └── app.py          Flask server: website + /api/predict (runs the PyTorch models)
├── website/            index.html, style.css, app.js  (front end)
├── models/             created by training: cnn.pt, mobilenet.pt, metrics.json, mistakes.json, samples.json, report.txt, plots/
├── data/               created on first run: EMNIST download (about 560 MB)
├── requirements.txt
└── .vscode/            interpreter setting + Run buttons
```

## Setup (once)
1. Open the `DL_Letter_Recognition` folder in VS Code and install the **Python** extension.
2. The `.venv` is already created. VS Code picks it up from `.vscode/settings.json` (check the bottom-right corner shows `.venv`).
3. On a new PC, recreate it instead:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```
   PyTorch on Windows also needs the Microsoft Visual C++ Redistributable: https://aka.ms/vs/17/release/vc_redist.x64.exe

## Run
In the VS Code terminal (**Terminal → New Terminal**), or from the **Run and Debug** panel, which has ready-made entries:

| Step | Command | What it does |
|---|---|---|
| 0 (optional) | `python src/train.py --quick` | Checks the whole pipeline in a few minutes (10% of data, 1 epoch) |
| 1 | `python src/train.py` | Downloads EMNIST, trains both models and evaluates them on the test set |
| 2 | `python src/app.py` | Starts the website at **http://127.0.0.1:5000** |

Other options: `python src/train.py --model cnn` or `--model mobilenet` to train one model, `--cnn-epochs 15`, `--mnet-epochs 6`, `--mnet-size 96`. To re-evaluate without training, run `python src/evaluate.py`.

**Training time on this laptop (CPU only):** roughly 1–3 hours for both models with the default settings. The script prints progress with an ETA. The best epoch is saved after every epoch, so Ctrl+C keeps the best model so far.

## Method
| | Custom CNN (baseline) | MobileNetV2 (improved) |
|---|---|---|
| Init | Random, from scratch | ImageNet-pretrained (torchvision) |
| Input | 28×28×1 | Upscaled to 64×64×3 inside the model |
| Architecture | 3 × (Conv-BN-ReLU ×2, MaxPool, Dropout) → Dense 256 → 26 | MobileNetV2 features → Dropout → Linear 26 |
| Training | 10 epochs, AdamW, one-cycle LR 3e-3 | 1 epoch head only (LR 2e-3), then 4 epochs full fine-tune (LR 1e-3) |

- **Preprocessing:** orientation correction (raw EMNIST is transposed), scaling to [0, 1], normalization inside each model.
- **Augmentation:** random rotation ±12°, scale 0.9–1.1, shear, shift ±10%. Label smoothing 0.1.
- **Model selection:** best epoch on a stratified 10% validation split. The test set (20,800 images) is used only for the final evaluation.
- **Evaluation:** accuracy, per-class precision, recall and F1, macro averages, confusion matrix, most-confused pairs, misclassified examples. Results go to `models/report.txt` and `models/plots/`.

## Website
- **Draw** a letter (with undo), **upload** a photo, or pick an **EMNIST test sample**, either random or for a chosen letter. Samples show whether each model is right.
- Shows the 28×28 image the models see after the Python preprocessing. Photos are rotated using their EXIF data, and specks and border shadows are removed.
- Both models' predictions side by side: letter, confidence, top 5 and latency.
- **Evaluation** built from `models/metrics.json`: accuracy, metrics table, validation curves, per-letter F1 chart, a per-letter precision/recall/F1 table, an interactive confusion matrix, the most-confused pairs, and a download of the full report.
- **Error analysis:** key findings computed from the results (including a McNemar significance test), a gallery of misclassified test images (`models/mistakes.json`; click one to open it in the demo), limitations and possible improvements.
- **Acknowledgements** of datasets, pretrained models and libraries, and a list of what was implemented in this project.

## Acknowledgements (for the final report)
- **Dataset:** EMNIST, from Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: an extension of MNIST to handwritten letters*. NIST.
- **Pretrained model:** MobileNetV2 ImageNet weights from torchvision (Sandler et al., 2018).
- **Libraries:** PyTorch, torchvision, scikit-learn, matplotlib, Flask, Pillow, Chart.js.
- **Implemented by us:** the custom CNN, augmentation pipeline, training and evaluation code, transfer-learning wrapper and fine-tuning schedule, EMNIST-style preprocessing for drawn and photographed letters, the Flask API and the web interface.
