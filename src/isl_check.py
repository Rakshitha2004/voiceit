"""Guided evaluation. Put next to isl_pilot.py. No training file writes."""
from collections import Counter
from datetime import datetime
from time import monotonic, monotonic_ns
import csv
import random
import isl_pilot as pilot

WORDS = pilot.WORDS
ROUNDS = 3


def score(times, frames, aspect, library):
    try:
        seq = pilot.resample(times, frames)
    except ValueError as err:
        return "Tracking missed" if "Hand missing" in str(err) else "Too few frames"
    outcome = pilot.predict(pilot.describe(seq, aspect), library)
    return outcome.split(": ",1)[1] if outcome.startswith("Closest match: ") else "Unclear"


def report(rows):
    print("\nVOICEIT TEST SUMMARY")
    for word in WORDS:
        preds = Counter(p for target,p in rows if target==word)
        print(f"{word:10} {preds[word]}/{sum(preds.values())} correct | {dict(preds)}")
    print(f"Correct including all attempts: {sum(a==b for a,b in rows)}/{len(rows)}")


def main():
    import cv2
    import mediapipe as mp
    library = pilot.load()
    counts = dict(zip(WORDS,map(len,library)))
    print("Saved training clips:",counts)
    if min(counts.values())<pilot.N:
        raise SystemExit("Collect at least five samples per sign in isl_pilot.py first.")
    prompts = [word for _ in range(ROUNDS) for word in random.sample(WORDS,len(WORDS))]
    rows = []
    report_path = pilot.DATA.parent / datetime.now().strftime("check-%Y%m%d-%H%M%S-%f.csv")
    vision = mp.tasks.vision
    opts = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(pilot.MODEL)),
                                        running_mode=vision.RunningMode.VIDEO,num_hands=2)
    camera = cv2.VideoCapture(0)
    title = "VoiceIT | Guided test"
    previous, start, stamp = "Ready", None, -1
    try:
        if not camera.isOpened():
            raise RuntimeError("Close other camera programs and retry.")
        with vision.HandLandmarker.create_from_options(opts) as detector, report_path.open("x",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["prompt","result"])
            while len(rows)<len(prompts):
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera frame failed")
                h,w = frame.shape[:2]
                now = monotonic()
                stamp = max(stamp+1,monotonic_ns()//1000000)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                hands = pilot.pack(detector.detect_for_video(image,stamp))
                for row in hands:
                    if row[0]:
                        for x,y,z in row[1:].reshape(21,3):
                            cv2.circle(frame,(int(x*w),int(y*h)),3,(0,255,120),-1)
                action = "SPACE: start test   Q: quit"
                if start is not None:
                    t = now-start
                    if t<0:
                        action = f"Get ready {abs(t):.1f}s"
                    elif t<pilot.SECONDS:
                        times.append(t)
                        frames.append(hands)
                        action = f"SIGN NOW   {pilot.SECONDS-t:.1f}s"
                    else:
                        target = prompts[len(rows)]
                        result = score(times,frames,h/w,library)
                        previous = f"Last: {target} -> {result}"
                        print(previous)
                        rows.append((target,result))
                        writer.writerow(rows[-1])
                        f.flush()
                        start = None
                        continue
                preview = cv2.copyMakeBorder(frame,110,0,0,0,cv2.BORDER_CONSTANT)
                for i,text in enumerate([f"{len(rows)+1}/{len(prompts)}   {prompts[len(rows)]}",action,previous]):
                    cv2.putText(preview,text,(10,30+34*i),cv2.FONT_HERSHEY_SIMPLEX,min(.8,w/760),
                                (70,245,170) if i==1 else (255,255,255),2,cv2.LINE_AA)
                cv2.imshow(title,preview)
                key=cv2.waitKey(1)&255
                if key in (81,113,27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    break
                if key==32 and start is None:
                    times, frames = [], []
                    start = monotonic()+2
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if rows:
            report(rows)
            print("Results:",report_path)


if __name__=="__main__":
    main()
