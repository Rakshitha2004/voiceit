"""VoiceIT personal hand-shape demo. Run from the repository with Python 3.12."""
from pathlib import Path
from time import monotonic, monotonic_ns
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models' / 'hand_landmarker.task'
DATA = ROOT / '.venv' / 'voiceit-demo.npz'
LABELS = ('Open palm', 'Fist', 'Two fingers')
MIN_SAMPLES = 5


def features(hand, width, height):
    xyz = np.array([(lm.x, lm.y, lm.z) for lm in hand], dtype=np.float32)
    if xyz.shape != (21, 3) or not np.isfinite(xyz).all():
        return None
    if np.any((xyz[:, :2] < 0) | (xyz[:, :2] > 1)):
        return None
    xyz[:, 1] *= height / width
    relative = xyz - xyz[0]
    scale = np.linalg.norm(relative[9])
    if scale < 0.02:
        return None
    return (relative / scale).flatten()


def descriptor(x):
    # Bone-length ratios and distances are insensitive to rotation and reflection.
    p = x.reshape(-1,21,3)
    base = p[:,[5,9,13,17]]
    tips = p[:,[8,12,16,20]]
    dist = lambda a,b: np.linalg.norm(a-b, axis=-1)
    reach = dist(tips,base)
    lengths = sum(dist(p[:,j:j+13:4],p[:,j+1:j+14:4]) for j in [5,6,7])
    straight = reach / np.maximum(lengths,1e-6)
    wrist = dist(tips,p[:,0:1])
    return np.concatenate([wrist,reach,2*straight,dist(p[:,4:5],p[:,0:1])], axis=1)


def classify(vector, samples, ids):
    if vector is None or min(np.bincount(ids, minlength=3)) < MIN_SAMPLES:
        return None, 'Need five samples per shape'
    d = np.abs(descriptor(samples)-descriptor(vector)).mean(axis=1)
    scores = [np.sort(d[ids==i])[:2].mean() for i in range(3)]
    a,b = np.argsort(scores)[:2]
    message = f'{LABELS[a]}  distance {scores[a]:.2f}'
    if scores[a] > 0.24:
        return None, 'No close sample | ' + message
    if scores[b]-scores[a] < 0.06:
        return None, 'Ambiguous | ' + message
    return int(a), 'Match | ' + message


from collections import deque
def smooth(history, prediction, now, valid):
    if not valid or (history and now-history[-1][0] > .4):
        history.clear()
    if not valid:
        return ''
    history.append((now,prediction))
    while history and now-history[0][0] > .35:
        history.popleft()
    if len(history) < 3 or now-history[0][0] < .12:
        return ''
    values = [p for _,p in history]
    for i,label in enumerate(LABELS):
        if values.count(i) >= .65*len(values) and i in values[-2:]:
            return label
    return ''


def main():
    import cv2
    import mediapipe as mp
    import pyvirtualcam
    if not MODEL.exists():
        raise SystemExit(f'Missing hand tracking model at {MODEL}')
    if not DATA.parent.exists():
        raise SystemExit('Run this file from src inside the VoiceIT project with its .venv folder.')
    samples = np.empty((0, 63), dtype=np.float32)
    ids = np.empty(0, dtype=int)
    if DATA.exists():
        with np.load(DATA, allow_pickle=False) as data:
            samples, ids = data['samples'], data['ids']
    # Keep the original training set untouched.
    saved = DATA.with_name('voiceit-v2.npz')
    if saved.exists():
        with np.load(saved, allow_pickle=False) as data:
            samples, ids = data['samples'], data['ids']
    history = deque()
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    cap = cv2.VideoCapture(0)
    output = None
    stamp = -1
    title = 'VoiceIT | Gesture test v2'
    try:
        if not cap.isOpened():
            raise RuntimeError('Close other camera apps and retry.')
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('No camera frame received.')
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                stamp = max(stamp + 1, monotonic_ns() // 1_000_000)
                hands = detector.detect_for_video(image, stamp).hand_landmarks
                vector = features(hands[0], w, h) if len(hands) == 1 else None
                counts = np.bincount(ids, minlength=3)
                ready = min(counts) >= MIN_SAMPLES
                pred, hint = classify(vector, samples, ids)
                label = smooth(history, pred, monotonic(), vector is not None)
                # Fit the complete image above a dedicated caption strip.
                canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
                ratio = min(1280/w, 610/h)
                tw, th = round(w*ratio), round(h*ratio)
                x = (1280 - tw)//2
                canvas[:th, x:x+tw] = cv2.resize(frame, (tw, th))
                canvas[610:] = (45, 28, 19)
                font = cv2.FONT_HERSHEY_SIMPLEX
                if label:
                    text = 'Gesture demo: ' + label
                    width = cv2.getTextSize(text, font, 1.45, 3)[0][0]
                    cv2.putText(canvas, text, ((1280-width)//2, 682), font, 1.45, (255,)*3, 3, cv2.LINE_AA)
                if output is not None:
                    output.send(canvas)
                    output.sleep_until_next_frame()
                # Local controls and landmarks never go to Meet.
                preview = cv2.resize(canvas, (960, 540))
                for hand in hands:
                    for lm in hand:
                        cv2.circle(preview, (int(.75*(x+lm.x*tw)), int(.75*lm.y*th)), 3, (0,255,120), -1)
                status = 'LIVE TO VIRTUAL CAMERA' if output else 'LOCAL ONLY'
                if vector is None:
                    hint = 'Show ONE hand' if len(hands)!=1 else 'Center full hand and wrist'
                lines = [status + '  |  ' + hint,
                         '    '.join(f'{i+1} {name}: {counts[i]}' for i,name in enumerate(LABELS)),
                         'V output on/off   U undo sample   Q quit']
                cv2.rectangle(preview, (0,0), (960,82), (40,24,16), -1)
                for row, line in enumerate(lines):
                    cv2.putText(preview, line, (12,22+25*row), font,.60,(240,250,250),1,cv2.LINE_AA)
                cv2.imshow(title, preview)
                key = cv2.waitKey(1) & 255
                if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    break
                if key in (ord('v'), ord('V')):
                    if output is not None:
                        output.close()
                        output = None
                    elif ready:
                        output = pyvirtualcam.Camera(width=1280,height=720,fps=30,
                            fmt=pyvirtualcam.PixelFormat.BGR,backend='obs')
                    else:
                        print('Collect 5 samples for each shape first.')
                elif output is None:
                    if key in (49,50,51) and vector is not None:
                        samples = np.vstack((samples,vector))
                        ids = np.append(ids,key-49)
                    elif key in (ord('u'),ord('U')) and ids.size:
                        samples,ids = samples[:-1],ids[:-1]
                    else:
                        continue
                    history.clear()
                    np.savez(saved,samples=samples,ids=ids)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if output is not None:
            output.close()


if __name__ == '__main__':
    main()
