"""
app.py
-------
Main application script for real-time pose detection.
Integrates all modules and provides hooks for future health/fitness analytics.
"""

import cv2
from pose_module import PoseDetector
from utils import calculate_angle, export_posture_data
import numpy as np

def main():
    detector = PoseDetector()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    counter = 0
    stage = None

    while cap.isOpened():
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        if not ret:
            break

        results = detector.process_frame(frame)
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            try:
                shoulder = [landmarks[11].x, landmarks[11].y]
                elbow = [landmarks[13].x, landmarks[13].y]
                wrist = [landmarks[15].x, landmarks[15].y]

                angle = calculate_angle(shoulder, elbow, wrist)
                cv2.putText(frame, f"{int(angle)}°",
                            tuple(np.multiply(elbow, [640, 480]).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                if angle > 160:
                    stage = "down"
                if angle < 30 and stage == "down":
                    stage = "up"
                    counter += 1
                    print(f"Rep Count: {counter}")

                    # Simulated integration hook
                    export_posture_data(counter, stage)

            except Exception as e:
                print("Error:", e)

        frame = detector.draw_landmarks(frame, results)

        # UI display
        cv2.rectangle(frame, (0, 0), (250, 80), (245, 117, 16), -1)
        cv2.putText(frame, 'REPS', (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(frame, str(counter), (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
        cv2.putText(frame, 'STAGE', (120, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(frame, str(stage), (120, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

        cv2.imshow('Pose Detection System', frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
