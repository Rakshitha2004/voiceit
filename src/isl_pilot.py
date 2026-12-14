"""VoiceIT isolated sign pilot. No video or audio is saved."""
from pathlib import Path
from time import monotonic, monotonic_ns
from uuid import uuid4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hand_landmarker.task"
DATA = Path.home() / "VoiceIT-data" / "pilot-v1"
WORDS = ("Hello", "Thank you", "Yes", "No", "Please")
N = 5
SECONDS = 2.0


def pack(result):
    # Preserve both hands, including location and depth. Avoid swapping slots
    # when the detector changes the order of the returned hands.
    out = np.zeros((2, 64), np.float32)
    for hand, side in zip(result.hand_landmarks, result.handedness):
        slot = int(side[0].category_name == 'Right')
        if out[slot,0]:
            return np.zeros_like(out)
        out[slot,0] = 1
        out[slot,1:] = np.array([(p.x,p.y,p.z) for p in hand]).ravel()
    return out


def resample(times, frames):
    if len(times)<10 or times[-1]-times[0]<1.5:
        raise ValueError("Too few frames. Retry.")
    t = np.linspace(0, SECONDS, 32, endpoint=False)
    idx = np.abs(np.array(times)[:,None]-t).argmin(axis=0)
    seq = np.stack(frames)[idx]
    if np.count_nonzero(seq[:,:,0].any(axis=1)) < 16:
        raise ValueError("Hand missing too often. Keep hands visible and retry.")
    return seq


def describe(seq, aspect):
    # Retain wrist movement separately from each hand's normalised shape.
    p = seq[:,:,1:].reshape(32,2,21,3).copy()
    p[:,:,:,1] *= aspect
    wrist = p[:,:,0:1].copy()
    p -= wrist
    scale = np.maximum(.025, np.linalg.norm(p[:,:,9],axis=-1))
    p /= scale[:,:,None,None]
    return np.concatenate([p.reshape(32,2,63), wrist[:,:,0,:]*6, seq[:,:,:1]*3],axis=2)


def predict(query, library):
    # Baseline sequence matching. Scores are distances, not probabilities.
    scores = []
    for examples in library:
        if len(examples)<N:
            scores.append(float("inf"))
            continue
        distances = np.linalg.norm(np.stack(examples)-query,axis=-1).mean(axis=(1,2))
        scores.append(np.sort(distances)[:2].mean())
    first,second = np.argsort(scores)[:2]
    if scores[first] >= .85 * scores[second]:
        return "Unclear - try again"
    return "Closest match: " + WORDS[first]


def load():
    library = [[] for _ in WORDS]
    for path in sorted(DATA.glob("*.npz")):
        with np.load(path,allow_pickle=False) as z:
            library[int(z["label"])].append(describe(z["sequence"],float(z["aspect"])))
    return library


def main():
    import cv2
    import mediapipe as mp
    if not MODEL.exists():
        raise SystemExit(f"Missing {MODEL}. Place isl_pilot.py in src.")
    DATA.mkdir(exist_ok=True,parents=True)
    print("Local landmark files:",DATA)
    library = load()
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,num_hands=2)
    selected, start, stamp = 0, None, -1
    action = ""
    message = "Watch a reference first. SPACE saves a sample. T tests."
    session = []
    title = "VoiceIT - ISL practice"
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise RuntimeError("Close Meet, OBS and other camera programs first.")
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("No camera frame received.")
                now = monotonic()
                h,w = frame.shape[:2]
                stamp = max(stamp+1,monotonic_ns()//1000000)
                img = mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                hand = pack(detector.detect_for_video(img,stamp))
                if start is not None:
                    dt = now-start
                    name = WORDS[selected] if action=="SAVE" else "any trained sign"
                    if dt < 0:
                        message = f"Get ready for {name} in {-dt:.1f}s"
                    elif dt < SECONDS:
                        message = f"{action} - Sign {name} ONCE now! {SECONDS-dt:.1f}s"
                        frames.append(hand)
                        times.append(dt)
                    else:
                        start = None
                        try:
                            seq = resample(times,frames)
                        except ValueError as err:
                            message = str(err)
                        else:
                            desc = describe(seq,h/w)
                            if action == "TEST":
                                message = predict(desc,library) + "  (test only, unsaved)"
                            else:
                                path = DATA / (uuid4().hex+".npz")
                                np.savez_compressed(path,sequence=seq,aspect=h/w,label=selected,word=WORDS[selected])
                                library[selected].append(desc)
                                session.append((selected,path))
                                message = "Saved " + WORDS[selected] + ". SPACE again or choose another sign."
                        print(message)
                canvas = np.zeros((690,960,3),np.uint8)
                ratio = min(960/w,540/h)
                tw,th = round(w*ratio),round(h*ratio)
                left = (960-tw)//2
                canvas[100:100+th,left:left+tw] = cv2.resize(frame,(tw,th))
                for row in hand:
                    if row[0]:
                        for x,y,z in row[1:].reshape(21,3):
                            cv2.circle(canvas,(int(left+x*tw),int(100+y*th)),3,(0,255,120),-1)
                counts = "    ".join(f"{i+1} {word}: {len(library[i])}" for i,word in enumerate(WORDS))
                for y,text in [(25,counts),(55,"Selected: "+WORDS[selected]+"   |   Hands: "+str(int(hand[:,0].sum()))),
                               (86,message),(672,"1-5 select   SPACE record   T test   U undo last new clip   Esc cancel   Q quit")]:
                    cv2.putText(canvas,text,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.64,(90,245,185) if y==86 else (245,245,245),1,cv2.LINE_AA)
                cv2.imshow(title,canvas)
                key = cv2.waitKey(1)&255
                if key in (81,113) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    break
                if key==27 and start is not None:
                    start=None
                    message="Cancelled"
                if start is not None:
                    continue
                if 49<=key<=53:
                    selected=key-49
                    message="SPACE to record "+WORDS[selected]
                elif key in (85,117) and session:
                    i,path=session.pop()
                    path.unlink(missing_ok=True)
                    library[i].pop()
                    message="Removed last new sample of "+WORDS[i]
                elif key in (32,84,116):
                    if key!=32 and sum(len(group)>=N for group in library)<2:
                        message="Record five examples each of at least two signs first."
                        continue
                    action="SAVE" if key==32 else "TEST"
                    start=monotonic()+2
                    frames,times=[],[]
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__=="__main__":
    main()
