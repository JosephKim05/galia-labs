# Galia Labs

Training software that helps drone and sensor operators spot people and hazards faster, and stay sharp during long search missions.

## The problem
Drone programs are growing fast, but the people watching the video are not getting better at searching. Attention fades on long missions, and today's training is mostly in-person courses and flight practice. Search skill is rarely measured.

## What Galia Labs does
- **Desk-based practice:** trainees search real drone footage for people.
- **Scoring:** hits, misses, false alarms and time for every scene, checked against labeled answers.
- **Difficulty levels:** fog, darkness and blur make scenes harder (levels 1-3). Level 4 adds camera noise only, the effect that hurt the detector most.
- **Fair targets:** people too small to see (under 15 px by default) are not scored, and images with only tiny people are skipped.
- **Planned:** attention-over-time scoring, webcam eye tracking, adaptive practice, and AI-alert training (learning when to trust an AI's suggestions).

## Status: early prototype (Dec 2026)
- `src/trainer_v0.py`: click-to-spot trainer with scoring, using the VisDrone dataset as the answer key.
- `src/results_chart.py`: charts detection rate, false clicks and search speed per session (`results/progress.png`) and detection rate by difficulty level (`results/by_level.png`) from the trainer log.
- `src/stress_test.py`: applies blur, darkness, fog, noise and altitude effects to images and measures how a detector's results change. Reused for trainer difficulty levels.

## Try it
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/trainer_v0.py --rounds 3            # clear images
python src/trainer_v0.py --rounds 3 --level 2  # fog, dark, blur
python src/trainer_v0.py --rounds 3 --level 4  # camera noise
python src/trainer_v0.py --min-size 20         # only score people 20+ px
python src/results_chart.py                    # chart your progress
```
Download the VisDrone2019-DET-val set into `data/` first (images and annotations folders).

## Contact
Joseph Kim, University of Illinois Urbana-Champaign: jkkim5@illinois.edu
