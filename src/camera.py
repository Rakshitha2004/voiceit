import cv2
import time
import pyvirtualcam

# Initialize physical webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Unable to access camera")
    exit()

# Get webcam properties
width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = 30

captions = [
    "Hello, Welcome to VoiceIT!",
    "I have a question.",
    "Please repeat that.",
    "Thank you.",
    "I agree."
]

index = 0
last_updated = time.monotonic()

try:
    # Initialize virtual camera
    with pyvirtualcam.Camera(
        width=width,
        height=height,
        fps=fps,
        fmt=pyvirtualcam.PixelFormat.BGR,
        backend="obs"
    ) as virtual_camera:

        print("Virtual camera started")
        print("Device:", virtual_camera.device)

        while True:
            success, frame = camera.read()

            if not success:
                print("Unable to capture frame")
                break

            # Update captions every 4 seconds
            current_time = time.monotonic()

            if current_time - last_updated >= 4:
                index = (index + 1) % len(captions)
                last_updated = current_time

            # Add caption to frame
            cv2.putText(
                frame,
                captions[index],
                (30, height - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            # Send modified frame to virtual camera
            virtual_camera.send(frame)

            # Display local preview
            cv2.imshow("VoiceIT", frame)

            virtual_camera.sleep_until_next_frame()

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()