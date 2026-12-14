"""VoiceIT isolated-sign demo. Requires isl_pilot.py and isl_compare.py in src."""
from time import monotonic, monotonic_ns
import numpy as np
import isl_pilot as pilot
from isl_compare import choose, distance

def match(times, frames, aspect, library):
    try:
        seq = pilot.resample(times, frames)
    except ValueError:
        return '', 'Tracking missed. Try again.'
    query = pilot.describe(seq, aspect)
    scores = [np.mean(sorted(distance(query, ref, 'dtw') for ref in group)[:2])
              for group in library]
    idx = choose(scores)
    if idx < 0:
        return '', 'Unclear. Try again.'
    return pilot.WORDS[idx], 'Recognised'

class Session:
    def __init__(self, library):
        self.library = library
        self.reset()

    def reset(self):
        self.phase = 'rest'
        self.absent = None
        self.last = 'Ready for setup'
        self.caption = ''
        self.expiry = 0
        self.frames, self.times = [], []

    def update(self, now, hand, aspect):
        visible = bool(hand[:,0].any())
        if now >= self.expiry:
            self.caption = ''
        if self.phase == 'rest':
            if visible:
                self.absent = None
            elif self.absent is None:
                self.absent = now
            elif now - self.absent >= .45:
                self.phase = 'ready'
        elif self.phase == 'ready' and visible:
            self.phase = 'capture'
            self.start = now
            self.frames, self.times = [], []
            self.caption = ''
        if self.phase == 'capture':
            elapsed = now - self.start
            if elapsed < pilot.SECONDS:
                self.frames.append(hand)
                self.times.append(elapsed)
                return f'Sign once | {pilot.SECONDS-elapsed:.1f}s left'
            self.caption, self.last = match(self.times, self.frames, aspect, self.library)
            self.expiry = now + 3
            self.phase, self.absent = 'rest', None
            print(self.caption or self.last)
        return ('Ready - raise hand and sign' if self.phase == 'ready'
                else self.last + ' | Lower hands out of view')

def main():
    import cv2
    import mediapipe as mp
    import pyvirtualcam
    library = pilot.load()
    print('Training clips:', dict(zip(pilot.WORDS, map(len,library))))
    if min(map(len,library)) < pilot.N:
        raise SystemExit('Need five clips per class. Check your pilot-v1 folder.')
    session = Session(library)
    vision = mp.tasks.vision
    opts = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(pilot.MODEL)),
        running_mode=vision.RunningMode.VIDEO,num_hands=2)
    title = 'VoiceIT | Isolated signs'
    output = None
    camera = cv2.VideoCapture(0)
    stamp = -1
    try:
        if not camera.isOpened():
            raise RuntimeError('Close other camera apps and try again.')
        with vision.HandLandmarker.create_from_options(opts) as detector:
            while True:
                ok,frame = camera.read()
                if not ok:
                    raise RuntimeError('Webcam frame unavailable')
                now = monotonic()
                h,w = frame.shape[:2]
                stamp = max(stamp+1,monotonic_ns()//1000000)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                hands = pilot.pack(detector.detect_for_video(image,stamp))
                hint = session.update(now,hands,h/w)
                canvas = np.zeros((720,1280,3),np.uint8)
                ratio = min(1280/w,610/h)
                tw,th = round(w*ratio),round(h*ratio)
                left = (1280-tw)//2
                canvas[:th,left:left+tw] = cv2.resize(frame,(tw,th))
                canvas[610:] = (43,27,18)
                font = cv2.FONT_HERSHEY_SIMPLEX
                if session.caption:
                    text = 'VoiceIT demo - ' + session.caption
                    width = cv2.getTextSize(text,font,1.45,3)[0][0]
                    cv2.putText(canvas,text,((1280-width)//2,682),font,1.45,(255,)*3,3,cv2.LINE_AA)
                if output is not None:
                    output.send(canvas)
                    output.sleep_until_next_frame()
                preview = cv2.resize(canvas,(960,540))
                for row in hands:
                    if row[0]:
                        for x,y,z in row[1:].reshape(21,3):
                            cv2.circle(preview,(int(.75*(left+x*tw)),int(.75*y*th)),3,(0,255,140),-1)
                preview = cv2.copyMakeBorder(preview,80,0,0,0,cv2.BORDER_CONSTANT)
                status = 'VIRTUAL CAMERA ON' if output else 'LOCAL ONLY'
                cv2.putText(preview,status+'   V toggle output   C clear/reset   Q quit',
                            (12,28),font,.65,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(preview,hint,(12,63),font,.78,(110,240,190),2,cv2.LINE_AA)
                cv2.imshow(title,preview)
                key = cv2.waitKey(1)&255
                if key in (27,81,113) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    break
                if key in (67,99):
                    session.reset()
                if key in (86,118):
                    session.reset()
                    if output is not None:
                        output.close()
                        output = None
                    else:
                        try:
                            output = pyvirtualcam.Camera(width=1280,height=720,fps=30,
                                fmt=pyvirtualcam.PixelFormat.BGR,backend='obs')
                        except RuntimeError as err:
                            print('Close OBS Studio and retry V.',err)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if output is not None:
            output.close()

if __name__ == '__main__':
    main()
