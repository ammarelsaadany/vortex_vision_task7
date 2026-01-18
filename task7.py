import cv2
import numpy as np
import os


def detect_red_targets_from_video(video_path):
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        print("Please make sure you put a video file named 'red_test.mp4' inside 'assets/input_images/'")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    print("Task 7 Started (Video Mode). Press 'q' to exit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("End of video.")
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_red1 = np.array([0, 60, 20])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        mask = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)

        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        target_count = 0
        for cnt in contours:
            if cv2.contourArea(cnt) > 1000:
                target_count += 1
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, "Target", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.putText(frame, f"Targets: {target_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow('Task 7: Red Target Detection (Video)', frame)

        if cv2.waitKey(20) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    video_file = "D:\Amar\computer vision/tasks_material_week1&2/tasks_material_week1&2\Task7\RTSPCamera6.mp4"
    detect_red_targets_from_video(video_file)