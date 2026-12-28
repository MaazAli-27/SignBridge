# SignBridge

**Word-level American Sign Language (ASL) recognition from a webcam.**

Sign one word in front of your camera and SignBridge shows the top 3 predictions with confidence scores.

## Contents
- [Features](#features)
- [How it works](#how-it-works)
- [Results](#results)
- [Dataset](#dataset)
- [Model](#model)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Training](#training)
- [Running the app](#running-the-app)
- [API](#api)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Future work](#future-work)
- [License](#license)

## Features
- Recognizes 100 ASL words
- Landing page introducing the project; the camera opens only on request
- 3-second countdown before recording
- Live hand detection indicator
- Confidence bars for the top 3 predictions
- Transcript with Speak, Copy, Undo and Clear
- Space bar to start and stop recording

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe Holistic]
    B --> C[FastAPI backend]
    C --> D[Preprocessing]
    D --> E[Transformer]
    E --> F[Top 3 words]
    F --> G[React UI]
```

1. The React app records webcam frames.
2. MediaPipe Holistic runs in the browser and extracts 543 keypoints per frame.
3. The keypoints (not the video) are sent to the backend.
4. The backend preprocesses them and runs the model.
5. The top 3 words are returned and displayed.

## Results

| Metric (100 test videos) | Score |
|---|---|
| Top-1 accuracy | 67.0% |
| Top-5 accuracy | 90.0% |

- **Top-1:** the first prediction is correct.
- **Top-5:** the correct word is among the five best predictions. The app displays three.

Some WLASL100 videos were unavailable, so these numbers are not directly comparable with published benchmarks. Live webcam accuracy has not been formally measured.

## Dataset
[WLASL](https://github.com/dxli94/WLASL) (Word-Level American Sign Language), 100-word subset, downloaded from [Kaggle](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed).

| Split | Videos |
|---|---|
| Train | 748 |
| Validation | 165 |
| Test | 100 |
| **Total** | **1,013** |

Example words: book, drink, computer, before, chair, go, clothes, who, candy, cousin.

To print all 100 words:

```powershell
python -c "import torch; print(torch.load('asl_model.pt')['words'])"
```

## Vocabulary

| Group | Words |
|---|---|
| A–B | accident, africa, all, apple, basketball, bed, before, bird, birthday, black, blue, book, bowling, brown, but |
| C | can, candy, chair, change, cheat, city, clothes, color, computer, cook, cool, corn, cousin, cow |
| D–G | dance, dark, deaf, decide, doctor, dog, drink, eat, enjoy, family, fine, finish, fish, forget, full, give, go, graduate |
| H–M | hat, hearing, help, hot, how, jacket, kiss, language, last, later, letter, like, man, many, medicine, meet, mother |
| N–S | need, no, now, orange, paint, paper, pink, pizza, play, pull, purple, right, same, school, secretary, shirt, short, son, study |
| T–Y | table, tall, tell, thanksgiving, thin, thursday, time, walk, want, what, white, who, woman, work, wrong, year, yes |

## Model

### Preprocessing
- Keeps 88 points: 21 per hand, 6 pose points (shoulders, elbows, wrists) and 40 lip points
- Drops frames without hands, if at least 4 frames contain a hand
- Limits each clip to 64 frames
- Centres on the shoulders and scales by shoulder width
- Replaces missing points with zeros

### Architecture

| Layer | Details |
|---|---|
| Input | 352 values per frame (88 points, x and y, plus velocity) |
| Embedding | Linear to 128, LayerNorm, GELU, dropout |
| Position | Learned positional embedding |
| Encoder | 3 Transformer layers, 4 heads, feed-forward size 256 |
| Pooling | Mean over frames |
| Output | Linear layer, 100 classes |

### Training settings

| Setting | Value |
|---|---|
| Optimizer | AdamW (weight decay 0.05) |
| Scheduler | OneCycle, peak learning rate 0.001 |
| Epochs | 150 |
| Batch size | 32 |
| Loss | Cross-entropy with label smoothing 0.1 |
| Gradient clipping | 1.0 |
| Model selection | Best validation top-1 |

### Data augmentation
Speed change, mirroring, rotation, scaling, shifting and random noise.

## Tech stack

| Area | Tools |
|---|---|
| Model | Python 3.11, PyTorch, NumPy |
| Keypoints | MediaPipe, OpenCV |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |

## Project structure

```
SignBridge/
├── frontend/
│   ├── src/
│   │   ├── App.jsx           page switching
│   │   ├── Landing.jsx       landing page
│   │   ├── Recognizer.jsx    camera and predictions
│   │   ├── main.jsx          entry point
│   │   └── style.css         styles
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── download_data.py          downloads the dataset
├── check_data.py             counts available videos
├── extract.py                extracts keypoints
├── model.py                  preprocessing and model
├── train.py                  training
├── evaluate.py               test accuracy
├── main.py                   backend API
├── test_api.py               backend test
├── asl_model.pt              trained model
└── README.md
```

## Installation

### Requirements
- Windows with PowerShell
- Python 3.11
- Node.js (LTS)
- A webcam and an internet connection

### Setup

```powershell
git clone https://github.com/MaazAli-27/SignBridge.git
cd SignBridge
py -3.11 -m venv venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\venv\Scripts\Activate.ps1
pip install mediapipe==0.10.21 opencv-python torch fastapi uvicorn kagglehub
```

## Training
Skip this section if you only want to run the app with the included `asl_model.pt`.

```powershell
python download_data.py    # about 5 GB
python check_data.py
python extract.py          # can take an hour or more on a CPU
python train.py
python evaluate.py
```

A GPU is not required.

## Running the app

**Terminal 1: backend**

```powershell
.\venv\Scripts\Activate.ps1
uvicorn main:app --reload
```

**Terminal 2: frontend**

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

### Usage
1. Click **Start recognizing** and allow camera access.
2. Keep your head, shoulders and hands in view.
3. Click **Record sign** or press Space.
4. After the countdown, sign one word.
5. Click **Stop** to see the prediction.

## API

### `POST /predict`

**Request:** a list of frames, each with 543 `[x, y]` points in the order face (468), left hand (21), pose (33), right hand (21). Missing points are `null`.

```json
{ "frames": [[[0.51, 0.32], [null, null]]] }
```

The example is shortened. At least 4 full frames are required.

**Response:**

```json
[
  { "word": "drink", "confidence": 0.96 },
  { "word": "white", "confidence": 0.002 },
  { "word": "cousin", "confidence": 0.002 }
]
```

**Errors:** `400` if there are too few frames, the shape is wrong or no hand is detected.

Interactive docs: http://localhost:8000/docs

## Troubleshooting

| Problem | Fix |
|---|---|
| `No suitable Python runtime found` | Install Python 3.11 |
| MediaPipe version not found | Check that the environment uses Python 3.11 |
| `asl_model.pt` not found | Run the backend from the project root |
| `Failed to fetch` in the app | Start the backend on port 8000 |
| Camera does not open | Allow camera access in the browser and close other camera apps |
| `No hand detected` | Keep your hands inside the frame and improve lighting |

## Limitations
- 100 words only, one at a time, no full sentences
- About 7 training videos per word
- Always predicts a known word, even for random movements
- Accuracy depends on lighting, framing and signing style
- Runs locally only
- Not a replacement for a human interpreter

## Future work
- Pakistan Sign Language support
- More words and training data
- A "no sign" class
- Sentence-level recognition
- Online deployment

## License
The WLASL dataset is provided under the Computational Use of Data Agreement (C-UDA): academic and computational use only, no commercial use.

## Author
**Maaz** ([MaazAli-27](https://github.com/MaazAli-27)), Computer Science, NED University of Engineering & Technology

