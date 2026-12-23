"""Ceiling reader v2. Requires mediapipe==0.10.35 on this Mac.
S toggles control; Q quits (camera window focused). Ctrl+C stops in Terminal.
One combined mode: pinch drag, two-finger scroll, two-hand pinch zoom.
"""
import math
import time
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
import pyautogui

MODEL = Path(__file__).with_name('hand_landmarker.task')
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'


def distance(a, b, w, h):
    return math.hypot((a.x-b.x)*w, (a.y-b.y)*h)


def pinch_ratio(p, w, h):
    return distance(p[4], p[8], w, h)/max(distance(p[0], p[9], w, h), 1)


def scroll_pose(p):
    # Two extended fingers, ring and little finger folded. Intended for upright hands.
    return (p[8].y < p[6].y-0.015 and p[12].y < p[10].y-0.015
            and p[16].y > p[14].y and p[20].y > p[18].y)


def main():
    if not MODEL.exists():
        print('Downloading hand-tracking model...')
        temporary = MODEL.with_suffix('.download')
        try:
            urllib.request.urlretrieve(MODEL_URL, temporary)
            temporary.replace(MODEL)
        finally:
            temporary.unlink(missing_ok=True)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL),
                                         delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError('Camera unavailable.')
    sw, sh = pyautogui.size()
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.01
    active = False
    click_armed = False
    click_latched = False
    last_click = 0.0
    smooth = None
    armed = False
    pinch_start = None
    dragging = False
    drag_anchor = None
    cursor_anchor = None
    scroll_anchor = None
    scroll_pending = 0.0
    scroll_since = None
    scroll_last_time = 0.0
    scroll_last_pose = 0.0
    zoom_anchor = None
    last_zoom = 0.0
    blocked_until = 0.0
    timestamp = -1
    label = 'PAUSED'

    def release_mouse():
        nonlocal dragging
        if dragging:
            # Release even if the cursor has reached a fail-safe corner.
            saved = pyautogui.FAILSAFE
            try:
                pyautogui.FAILSAFE = False
                pyautogui.mouseUp()
            finally:
                pyautogui.FAILSAFE = saved
                dragging = False

    print('S: enable/pause; Q: quit, with camera window focused. Ctrl+C in Terminal stops.')
    print('Middle + thumb pinch: click. Index + thumb pinch and move: drag.')
    print('Two fingers up: scroll. Both hands pinched: spread/together to zoom in Preview.')
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError('Camera stopped providing frames.')
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                timestamp = max(timestamp+1, int(time.monotonic()*1000))
                result = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), timestamp)
                hands = result.hand_landmarks
                now = time.monotonic()
                for p in hands:
                    for point in p:
                        cv2.circle(frame, (int(point.x*w), int(point.y*h)), 4, (100, 220, 150), -1)
                ratios = [pinch_ratio(p, w, h) for p in hands]
                middle_ratios = [distance(p[4], p[12], w, h)/max(distance(p[0], p[9], w, h), 1) for p in hands]
                if active and len(hands) == 1 and middle_ratios[0] > 0.60:
                    click_armed, click_latched = True, False
                zooming = len(hands) == 2 and all(r < 0.38 for r in ratios)
                if not active or not hands:
                    click_armed, click_latched = False, False
                    release_mouse()
                    armed, pinch_start, smooth = False, None, None
                    scroll_anchor, scroll_since, zoom_anchor = None, None, None
                    scroll_pending = 0.0
                    label = 'PAUSED' if not active else 'NO HAND'
                elif len(hands) == 1 and (dragging or (ratios[0] < 0.40 and armed and not click_latched and middle_ratios[0] > 0.48)):
                    # Explicit selection mode: immediate pinch-to-drag, no dwell timer.
                    zoom_anchor, scroll_anchor, scroll_since = None, None, None
                    if len(hands) != 1:
                        release_mouse()
                        armed, smooth = False, None
                        label = 'SELECT: show only ONE hand'
                    else:
                        p, ratio = hands[0], ratios[0]
                        index = p[8]
                        if ratio > 0.60:
                            release_mouse()
                            armed = True
                        if ratio < 0.40 and armed and not dragging:
                            cursor_anchor = pyautogui.position()
                            drag_anchor = (index.x, index.y)
                            smooth = tuple(cursor_anchor)
                            pyautogui.mouseDown()
                            dragging = True
                        if dragging:
                            tx = cursor_anchor.x+(index.x-drag_anchor[0])*sw/0.70
                            ty = cursor_anchor.y+(index.y-drag_anchor[1])*sh/0.70
                            target = (max(10, min(sw-11, tx)), max(10, min(sh-11, ty)))
                            smooth = tuple(a+0.40*(b-a) for a, b in zip(smooth, target))
                            pyautogui.moveTo(*smooth)
                            label = 'SELECT: dragging - open fingers to release'
                        elif armed:
                            x = min(1, max(0, (index.x-0.15)/0.70))
                            y = min(1, max(0, (index.y-0.15)/0.70))
                            target = (10+x*(sw-21), 10+y*(sh-21))
                            if smooth is None:
                                smooth = target
                            else:
                                smooth = tuple(a+0.25*(b-a) for a, b in zip(smooth, target))
                            pyautogui.moveTo(*smooth)
                            label = 'SELECT: point, then pinch and move'
                        else:
                            label = 'SELECT: open thumb and index first'
                elif zooming:
                    click_armed, click_latched = False, False
                    release_mouse()
                    armed, pinch_start, smooth = False, None, None
                    scroll_anchor, scroll_since = None, None
                    separation = distance(hands[0][8], hands[1][8], w, h)/w
                    if zoom_anchor is None:
                        zoom_anchor = max(separation, 0.01)
                    factor = separation/zoom_anchor
                    if now-last_zoom > 0.30 and (factor > 1.20 or factor < 0.83):
                        if factor > 1.20:
                            pyautogui.hotkey('command', 'shift', '=')
                        else:
                            pyautogui.hotkey('command', '-')
                        zoom_anchor = max(separation, 0.01)
                        last_zoom = now
                    blocked_until = now+0.45
                    label = 'ZOOM: spread / bring together'
                elif len(hands) > 1:
                    click_armed, click_latched = False, False
                    release_mouse()
                    armed, pinch_start, smooth = False, None, None
                    zoom_anchor, scroll_anchor, scroll_since = None, None, None
                    blocked_until = now+0.45
                    label = 'Pinch BOTH hands for zoom'
                else:
                    zoom_anchor = None
                    p, ratio = hands[0], ratios[0]
                    index = p[8]
                    if now < blocked_until:
                        label = 'Release fingers to resume'
                    elif click_latched or (middle_ratios[0] < 0.35 and ratio > 0.48 and click_armed):
                        scroll_anchor, scroll_since = None, None
                        scroll_pending = 0.0
                        armed = False
                        if not click_latched:
                            if now-last_click > 0.30:
                                pyautogui.click()
                                last_click = now
                            click_latched = True
                            click_armed = False
                        label = 'CLICK: open middle finger and thumb to reset'
                    elif (scroll_pose(p) or (scroll_since is not None and now-scroll_last_pose < 0.18)) and ratio > 0.48:
                        release_mouse()
                        armed, pinch_start, smooth = False, None, None
                        if scroll_pose(p):
                            scroll_last_pose = now
                        if scroll_since is None:
                            scroll_since, scroll_anchor = now, index.y
                            scroll_pending = 0.0
                            scroll_last_time = now
                        dt = min(now-scroll_last_time, 0.10)
                        scroll_last_time = now
                        if now-scroll_since < 0.30:
                            # Capture a comfortable resting height before scrolling.
                            scroll_anchor = index.y
                            label = 'SCROLL: hold still briefly'
                        else:
                            offset = scroll_anchor-index.y
                            dead_zone = 0.035
                            if abs(offset) > dead_zone:
                                # Up/down from resting height sets continuous scroll speed.
                                rate = math.copysign(min(10.0, (abs(offset)-dead_zone)*90), offset)
                                scroll_pending += rate*dt
                                ticks = int(scroll_pending)
                                if ticks:
                                    pyautogui.scroll(ticks)
                                    scroll_pending -= ticks
                                label = 'SCROLL UP' if offset > 0 else 'SCROLL DOWN'
                            else:
                                scroll_pending = 0.0
                                label = 'SCROLL: neutral / stopped'
                    else:
                        scroll_anchor, scroll_since = None, None
                        scroll_pending = 0.0
                        if ratio > 0.48:
                            armed = True
                            x = min(1, max(0, (index.x-0.15)/0.70))
                            y = min(1, max(0, (index.y-0.15)/0.70))
                            target = (10+x*(sw-21), 10+y*(sh-21))
                            if smooth is None:
                                smooth = target
                            else:
                                smooth = tuple(a+0.25*(b-a) for a, b in zip(smooth, target))
                            pyautogui.moveTo(*smooth)
                            label = 'POINT: middle pinch click / index pinch drag'
                        else:
                            label = 'Open thumb and index to resume'
                cv2.putText(frame, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 220, 150), 2)
                cv2.putText(frame, 'S: pause | Q: quit | All gestures enabled', (15, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
                cv2.imshow('Finger controller', frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('s'):
                    release_mouse()
                    active = not active
                    click_armed, click_latched = False, False
                    armed, pinch_start, smooth = False, None, None
                    scroll_anchor, scroll_since, zoom_anchor = None, None, None
                    blocked_until = now+0.3
                if cv2.getWindowProperty('Finger controller', cv2.WND_PROP_VISIBLE) < 1:
                    break
    except pyautogui.FailSafeException:
        print('Stopped: cursor reached screen corner.')
    except KeyboardInterrupt:
        print('Stopped.')
    finally:
        release_mouse()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
