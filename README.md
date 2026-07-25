<p align="center">
  <img src="logo.png" alt="Photo to Emoji logo" width="180">
</p>

<h1 align="center">Photo to Emoji</h1>

<p align="center">
  Real-time facial emotion recognition that mirrors your webcam feed as an emoji.
</p>

## How it works

1. **Face detection** — each webcam frame is grabbed with OpenCV and scanned with a Haar cascade (`haarcascade_frontalface_default.xml`) to locate faces.
2. **Emotion classification** — the detected face is cropped, resized to 48×48 grayscale, and passed through a CNN trained on the FER2013 dataset to predict one of 7 emotions.
3. **Emoji mapping** — the predicted emotion is mapped to a matching emoji image, which is displayed live next to the video feed.

Supported emotions: `Angry`, `Disgusted`, `Fearful`, `Happy`, `Neutral`, `Sad`, `Surprised`.

## Project structure

```
your_emoji/
├── gui.py              # Tkinter app: webcam feed + live emotion → emoji display
├── train.py             # Trains the CNN and saves weights/model
├── requirements.txt
├── data/
│   ├── train/            # Training images, one folder per emotion class
│   └── test/             # Validation images, one folder per emotion class
├── Emojis/               # Emoji image assets, one per emotion
└── Model/
    ├── emotion_model.h5
    └── emotion_model.weights.h5
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

## Usage

Run the app (uses the pretrained weights in `Model/`):

```bash
python gui.py
```

A window opens showing your webcam feed on one side and the emoji matching your current expression on the other. Click **Quit** to exit.

## Training your own model

The dataset (`data/`) and trained weights (`Model/*.h5`) are **not** tracked in this repo (see `.gitignore`) — you'll need to provide them yourself:

1. Download the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013) (or your own labeled face images) and place it under `data/train/<emotion>/` and `data/test/<emotion>/`, matching the class folders: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.
2. Run training:

   ```bash
   python train.py
   ```

This trains with data augmentation, early stopping, and learning-rate reduction on plateau, saving the best weights to `Model/emotion_model.weights.h5` and the full model to `Model/emotion_model.h5`. `gui.py` expects `Model/emotion_model.weights.h5` to exist before it can run.

## Requirements

- Python 3.x
- TensorFlow / Keras
- OpenCV
- Pillow
- NumPy
- SciPy

See `requirements.txt` for the full list.
