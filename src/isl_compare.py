"""Run beside isl_pilot.py in src. No edits to training files."""
import csv
import random
import sys
from time import monotonic, monotonic_ns
from datetime import datetime
import numpy as np
import isl_pilot as pilot

def track(d):
    # Only for this one-hand pilot. Choose the dominant track when both appear.
    present = d[:,:,-1]>0
    main = int(present.sum(0).argmax())
    rows = np.flatnonzero(present.any(1))
    slots = np.where(present[rows,main], main, 1-main)
    return d[rows,slots][:,None,:]

def distance(a,b,method):
    if method=="original":
        return float(np.linalg.norm(a-b,axis=-1).mean())
    if method=="one_hand":
        a,b=track(a),track(b)
    cost=np.linalg.norm(a[:,None]-b[None,:],axis=-1).mean(axis=-1)
    n,m=cost.shape
    # Symmetric DTW. Diagonal steps count twice for fixed total weight.
    dp=np.full((n+1,m+1),np.inf)
    dp[0,0]=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            c=float(cost[i-1,j-1])
            dp[i,j]=min(dp[i-1,j],dp[i,j-1],dp[i-1,j-1]+c)+c
    return dp[n,m]/(n+m)

def choose(scores):
    first,second=np.argsort(scores)[:2]
    return int(first) if scores[first]<.85*scores[second] else -1

def evaluate(lib,method):
    items=[(i,x) for i,group in enumerate(lib) for x in group]
    labels=np.array([i for i,x in items])
    d=np.full((len(items),len(items)),np.inf)
    for i,(_,x) in enumerate(items):
        for j in range(i):
            d[i,j]=d[j,i]=distance(x,items[j][1],method)
    mat=np.zeros((len(lib),len(lib)+1),int)
    for i,actual in enumerate(labels):
        scores=[np.sort(d[i,labels==c])[:2].mean() for c in range(len(lib))]
        mat[actual,choose(scores)]+=1
    print(method, 'correct',np.trace(mat),'unclear',mat[:,-1].sum())
    print(mat)
    return mat

WORDS=pilot.WORDS
ROUNDS=3
METHODS=("original","dtw","one_hand")

def score(times, frames, aspect, library):
    try:
        seq=pilot.resample(times,frames)
    except ValueError as err:
        reason="Tracking missed" if "Hand missing" in str(err) else "Too few frames"
        return [reason]*3
    x=pilot.describe(seq,aspect)
    results=[]
    for method in METHODS:
        scores=[np.mean(sorted(distance(x,y,method) for y in group)[:2]) for group in library]
        idx=choose(scores)
        results.append(WORDS[idx] if idx>=0 else "Unclear")
    return results

def report(rows):
    print("VOICEIT PAIRED TEST SUMMARY")
    for k,method in enumerate(METHODS,1):
        correct=sum(r[k]==r[0] for r in rows)
        wrong=sum(r[k] in WORDS and r[k]!=r[0] for r in rows)
        print(f"{method}: {correct}/{len(rows)} correct, {wrong} wrong labels, {len(rows)-correct-wrong} abstentions or misses")
        for w in WORDS:
            print(w, [r[k] for r in rows if r[0]==w])

def main():
    library = pilot.load()
    counts = dict(zip(WORDS,map(len,library)))
    print("Saved training clips:",counts)
    if min(counts.values())<pilot.N:
        raise SystemExit("Collect at least five samples per sign in isl_pilot.py first.")
    if "--offline" in sys.argv:
        print("Rows and columns:",WORDS,"plus final Unclear column")
        for method in METHODS:
            evaluate(library,method)
        return
    import cv2
    import mediapipe as mp
    prompts = [word for _ in range(ROUNDS) for word in random.sample(WORDS,len(WORDS))]
    rows = []
    report_path = pilot.DATA.parent / datetime.now().strftime("paired-%Y%m%d-%H%M%S-%f.csv")
    vision = mp.tasks.vision
    opts = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(pilot.MODEL)),
                                        running_mode=vision.RunningMode.VIDEO,num_hands=2)
    camera = cv2.VideoCapture(0)
    title = "VoiceIT | Original / DTW / One-hand DTW"
    previous, start, stamp = "Ready", None, -1
    try:
        if not camera.isOpened():
            raise RuntimeError("Close other camera programs and retry.")
        with vision.HandLandmarker.create_from_options(opts) as detector, report_path.open("x",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["prompt",*METHODS])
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
                        previous = "Last: " + " / ".join(result)
                        print(target, previous)
                        rows.append((target,*result))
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
