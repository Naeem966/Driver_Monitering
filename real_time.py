import cv2
import torch
import torch.nn.functional as F
import time
import csv
import os
from collections import deque, Counter
from datetime import datetime
from torchvision import transforms

from hybriddb_model import HybridDB
from config import DEVICE, CLASS_NAMES, IMAGE_SIZE


CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_WINDOW = 10
LOG_FILE = "runtime_logs.csv"



class EventLogger:

    def __init__(self, file_path):
        self.file_path = file_path
        self._initialize_file()

    def _initialize_file(self):
        if not os.path.exists(self.file_path):
            with open(self.file_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["Timestamp", "Predicted Class", "Confidence"])

    def log_event(self, label, confidence):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.file_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([timestamp, label, f"{confidence:.4f}"])


# =====================================================
# Transfer Control Module
# =====================================================

class TransferControlSystem:

    def __init__(self):
        self.control_active = False
        self.alert_start_time = None

    def initiate_transfer(self):
        if not self.control_active:
            print("🚨 ALERT: Initiating Autonomous Control")
            self.control_active = True
            self.alert_start_time = time.time()

    def reset(self):
        if self.control_active:
            alert_duration = time.time() - self.alert_start_time
            print(f"Control was active for {alert_duration:.2f} seconds")
        self.control_active = False
        self.alert_start_time = None



class DriverMonitoringSystem:

    def __init__(self, model_path):

        self.model = HybridDB()
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()

        self.logger = EventLogger(LOG_FILE)
        self.transfer_system = TransferControlSystem()

        self.smoothing_buffer = deque(maxlen=SMOOTHING_WINDOW)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Statistics
        self.total_frames = 0
        self.abnormal_frames = 0
        self.start_time = time.time()

    # -------------------------------------------------

    def predict(self, frame):

        img = self.transform(frame).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = self.model(img)
            probs = F.softmax(output, dim=1)
            confidence, pred = torch.max(probs, 1)

        return CLASS_NAMES[pred.item()], confidence.item()

    # -------------------------------------------------

    def smooth_prediction(self, label):
        self.smoothing_buffer.append(label)
        most_common = Counter(self.smoothing_buffer).most_common(1)[0][0]
        return most_common

    # -------------------------------------------------

    def compute_fps(self):
        elapsed = time.time() - self.start_time
        return self.total_frames / elapsed if elapsed > 0 else 0

    # -------------------------------------------------

    def run(self):

        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.total_frames += 1

            label, confidence = self.predict(frame)

            # Confidence filtering
            if confidence < CONFIDENCE_THRESHOLD:
                label = "Uncertain"

            label = self.smooth_prediction(label)

            # Decision logic
            if label == "Normal":
                self.transfer_system.reset()
                color = (0, 255, 0)
            elif label == "Uncertain":
                color = (255, 255, 0)
            else:
                self.abnormal_frames += 1
                self.transfer_system.initiate_transfer()
                self.logger.log_event(label, confidence)
                color = (0, 0, 255)

            fps = self.compute_fps()

            # Overlay Information
            cv2.putText(frame, f"State: {label}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.putText(frame, f"FPS: {fps:.2f}", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow(" Driver Monitoring", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        self.print_session_summary()

    # -------------------------------------------------

    def print_session_summary(self):

        total_time = time.time() - self.start_time
        abnormal_ratio = self.abnormal_frames / self.total_frames

        print("\n========== SESSION SUMMARY ==========")
        print(f"Total Frames: {self.total_frames}")
        print(f"Total Time: {total_time:.2f} seconds")
        print(f"Average FPS: {self.compute_fps():.2f}")
        print(f"Abnormal Frame Ratio: {abnormal_ratio:.4f}")
        print("Logs saved to:", LOG_FILE)
        print("=====================================\n")



if __name__ == "__main__":

    system = DriverMonitoringSystem(
        model_path="checkpoints/hybrid_db.pth"
    )

    system.run()