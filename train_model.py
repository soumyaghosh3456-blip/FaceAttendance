import cv2
import numpy as np
import os

dataset_path = "dataset"
if not os.path.exists(dataset_path):
    print("❌ Dataset folder not found!")
    exit()

# LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

print("🔄 Training model...")

for file in os.listdir(dataset_path):
    if file.endswith(".jpg"):
        img_path = os.path.join(dataset_path, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        try:
            id = int(file.split(".")[1])
        except:
            continue
        faces.append(img)
        ids.append(id)

ids = np.array(ids)
if len(faces) == 0:
    print("❌ No training data found!")
    exit()

recognizer.train(faces, ids)
recognizer.save("trainer.yml")
print("✅ Training completed successfully!")
print(f"📁 Total faces trained: {len(faces)}")
