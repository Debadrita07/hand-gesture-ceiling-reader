# Hand-gesture ceiling reader

Read papers projected onto a wall or ceiling without touching the computer. A webcam tracks your hands, and gestures move the cursor, click, drag, scroll and zoom.

https://www.instagram.com/reel/DeDBWTxBqnv/

## Gestures

| Gesture | Action |
| --- | --- |
| Point with your index finger | Move the cursor |
| Pinch thumb and middle finger | Click |
| Pinch thumb and index finger, then move | Drag or select |
| Index and middle finger up | Scroll; hand height sets the speed |
| Pinch with both hands, spread or close | Zoom in or out |

Keys, with the camera window focused: **S** turns control on or off, **Q** quits.

## How it works

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds 21 points on each hand in every webcam frame.
- Pinch distance is divided by hand size, so gestures work at different distances from the camera.
- Separate thresholds for starting and ending a pinch stop clicks and drags from flickering on and off.
- The cursor is smoothed with an exponential filter, and scrolling has a dead zone so a resting hand doesn't drift.

## Run it

Written for macOS: zoom uses the Command key. Python 3 and a webcam are required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python finger_controller.py
```

The hand-tracking model (about 8 MB) downloads on the first run. macOS will ask to allow camera access and, for cursor control, Accessibility access for Terminal.

Moving the cursor into a screen corner stops the program, as a safety feature of PyAutoGUI.
