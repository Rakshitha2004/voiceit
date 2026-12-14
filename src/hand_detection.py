import cv2
import mediapipe as mp
import numpy as np
import time

# Configure MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# Configure hand detection model
options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

# Define connections between hand landmarks
connections = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),

    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),

    # Middle finger
    (5, 9), (9, 10), (10, 11), (11, 12),

    # Ring finger
    (9, 13), (13, 14), (14, 15), (15, 16),

    # Little finger
    (13, 17), (17, 18), (18, 19), (19, 20),

    # Palm
    (0, 17)
]

# Initialize webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Unable to access camera")

try:
    with HandLandmarker.create_from_options(options) as detector:

        while True:

            # Capture video frame
            success, frame = camera.read()

            if not success:
                print("Unable to capture frame")
                break

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Convert to MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate timestamp in milliseconds
            timestamp = time.monotonic_ns() // 1_000_000

            # Detect hand landmarks
            result = detector.detect_for_video(
                mp_image,
                timestamp
            )

            height, width, _ = frame.shape

            # Process each detected hand
            for hand in result.hand_landmarks:

                points = []
                features = []

                # Extract landmark coordinates
                for landmark in hand:

                    # Convert to pixel coordinates for drawing
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    # Extract numerical features for ML
                    features.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                # Convert features into NumPy array
                features = np.array(features, dtype=np.float32)

                # Display extracted features in terminal
                print("Feature shape:", features.shape)
                print("Features:", features)

                # Draw white connecting lines
                for start, end in connections:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (255, 255, 255),
                        2
                    )

                # Draw green landmark points
                for point in points:

                    cv2.circle(
                        frame,
                        point,
                        5,
                        (0, 255, 0),
                        -1
                    )

            # Display number of hands detected
            cv2.putText(
                frame,
                f"Hands Detected: {len(result.hand_landmarks)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Display live video
            cv2.imshow("VoiceIT - Hand Detection", frame)

            # Press q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()