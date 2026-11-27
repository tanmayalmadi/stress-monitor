# StressSense: run steps

Project root: stress_monitor/

## 1. One-time setup
cd frontend/backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## 2. Train and build demo data (once)
cd ../../model
python train.py --input swell1_blocks.csv --original-checkpoint relative_stress_regression.pt --output relative_stress_regression_reduced.pt
python make_demo_csv.py

## 3. Download the face model (once)
cd ../extension
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

## 4. Start backend (every time)
cd ../frontend/backend
source venv/bin/activate
uvicorn main:app --port 8000
Dashboard: http://localhost:8000

## 5. Extension
chrome://extensions -> Developer mode -> Load unpacked -> select extension/
After any file change, click the reload icon on the extension card.
Popup -> Open camera -> allow camera. Keep that tab open.
Use the computer for 10+ minutes. Check http://localhost:8000/api/live
features_supplied should be 50 when the camera is feeding data.
