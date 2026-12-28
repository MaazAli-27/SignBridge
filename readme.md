# SignBridge

Word-level American Sign Language (ASL) recognition from a webcam. Sign one word and the app shows the top 3 predictions with confidence scores.

## Features
- Recognizes 100 ASL words
- Landing page and live camera page
- 3-second countdown, hand detection indicator
- Transcript with Speak, Copy, Undo and Clear

## How it works
1. The React app records webcam frames.
2. MediaPipe Holistic extracts face, hand and body keypoints (543 per frame).
3. 88 points (hands, lips, arms) are kept and normalized to the shoulders.
4. A Transformer encoder (3 layers, 4 heads, 128 features) classifies the sequence.
5. FastAPI returns the top 3 words.

## Results

| Metric (100 test videos) | Score |
|---|---|
| Top-1 accuracy | 67.0% |
| Top-5 accuracy | 90.0% |

Dataset: WLASL100 subset, 1,013 available videos (748 train, 165 validation, 100 test). Some videos were unavailable, so results are not directly comparable with published WLASL100 benchmarks.

## Tech stack
Python 3.11, PyTorch, MediaPipe, OpenCV, FastAPI, React, Vite

## Project structure

    SignBridge/
      data/              dataset and keypoints
      frontend/          React app
      download_data.py   downloads the dataset
      check_data.py      counts available videos
      extract.py         extracts keypoints
      model.py           preprocessing and model
      train.py           training
      evaluate.py        test accuracy
      main.py            FastAPI backend
      test_api.py        backend test
      asl_model.pt       trained model

## Setup (Windows, PowerShell)

    py -3.11 -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install mediapipe==0.10.21 opencv-python torch fastapi uvicorn kagglehub

## Train the model
Skip this if you already have `asl_model.pt`.

    python download_data.py
    python check_data.py
    python extract.py
    python train.py
    python evaluate.py

The dataset download is about 5 GB.

## Run the app
Terminal 1:

    .\venv\Scripts\Activate.ps1
    uvicorn main:app --reload

Terminal 2 (requires Node.js):

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173. An internet connection is needed to load MediaPipe in the browser.

## Usage
1. Click **Start recognizing** and allow the camera.
2. Keep your head, shoulders and hands in view.
3. Click **Record sign** or press Space.
4. Sign one word, then click **Stop**.

## Limitations
- 100 words only, one at a time, no full sentences
- About 7 training videos per word
- Always predicts a known word, even for random movements
- Live webcam accuracy may differ from test accuracy
- Not a replacement for a human interpreter

## Future work
- Pakistan Sign Language support
- More words and training data
- A "no sign" class
- Sentence-level recognition

## Dataset and license
[WLASL](https://github.com/dxli94/WLASL), used under the Computational Use of Data Agreement (C-UDA): academic use only, no commercial use.

