import cv2
import os
import time

# Load Haar Cascade
face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
if face_detector.empty():
    print("❌ Haar cascade file not found!")
    exit()

# Small delay to avoid camera lock issues
time.sleep(1)

# Open camera using DirectShow backend
cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cam.isOpened():
    print("❌ Cannot access camera!")
    exit()

# Safe User ID input
while True:
    user_id = input("Enter User ID (number only): ").strip()
    if user_id.isdigit():
        user_id = int(user_id)
        break
    else:
        print("❌ Please enter a valid numeric ID!")

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

count = 0
print("📷 Camera started. Look at the camera... Press ESC to exit")

try:
    while True:
        ret, frame = cam.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            cv2.imwrite(f"dataset/user.{user_id}.{count}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Image Count: {count}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Collecting Face Dataset", frame)

        # ESC key or 30 images
        if cv2.waitKey(1) & 0xFF == 27 or count >= 30:
            break

finally:
    cam.release()
    cv2.destroyAllWindows()
    print(f"✅ Dataset collection completed! {count} images saved.")
