# ProofFlight (working name)

Find where a drone's AI vision fails, before the drone flies.

## v0 goal (by Jan 15, 2027)
Show the core idea without a simulator:
1. Take an off-the-shelf object detector (YOLO).
2. Run it on aerial images (VisDrone dataset).
3. Make each image harder in controlled steps: blur, darkness, fog, noise, smaller objects (higher altitude).
4. Record where detection accuracy drops below a safe level.
5. Output a one-page "safe to fly when..." report (table + chart).

## v1 (Feb-Apr 2027, Cozad Demo Day)
Replace still images with 1,000+ simulated flights (FalconGym or similar), if the Mitra lab partnership happens.

## Layout
- `src/stress_test.py` - v0 script: detector x corruptions -> results.csv
- `data/` - images (not committed)
- `results/` - CSVs and charts (not committed)

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/stress_test.py --images data/sample --out results/run1.csv
```
