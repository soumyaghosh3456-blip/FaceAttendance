import cv2
import csv
from datetime import datetime
import os
import time

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
if not os.path.exists("trainer.yml"):
    print("❌ trainer.yml not found! Run train_model.py first.")
    exit()
recognizer.read("trainer.yml")

# Load Haar Cascade
faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
if faceCascade.empty():
    print("❌ Haar cascade file not found!")
    exit()

# Name mapping
names = {1: "Soumya", 2: "Sayan"}  # Add more IDs

# Attendance memory
marked_today = set()

# Small delay to ensure camera is free
time.sleep(1)

# Open camera with DirectShow
cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cam.isOpened():
    print("❌ Cannot access camera!")
    exit()

print("📷 Smart Attendance System Started... Press ESC to exit")

try:
    while True:
        ret, frame = cam.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6)

        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            id, confidence = recognizer.predict(face_img)

            if confidence < 65 and id in names:
                name = names[id]
                label = f"{name}"
                if name not in marked_today:
                    with open("attendance.csv", "a", newline="") as f:
                        writer = csv.writer(f)
                        now = datetime.now()
                        writer.writerow([name, now.date(), now.strftime("%H:%M:%S")])
                    marked_today.add(name)
                    print(f"✅ Attendance marked for {name}")
            else:
                name = "Unknown"
                label = "Unknown"

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Smart Face Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cam.release()
    cv2.destroyAllWindows()
    print("Camera released. Attendance system closed.")
