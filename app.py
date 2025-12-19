from flask import Flask, render_template, Response, jsonify, request, redirect, session, send_file
from flask import Flask, render_template, Response, jsonify
import cv2
import csv
from datetime import datetime
import time
import os
import atexit

app = Flask(__name__)
app.secret_key = "admin123"

# ==============================
# LOAD FACE RECOGNIZER
# ==============================
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
except AttributeError:
    print("❌ Install opencv-contrib-python")
    exit()

recognizer.read("trainer.yml")

# ==============================
# LOAD HAAR CASCADE
# ==============================
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# ==============================
# DATA
# ==============================
names = {1: "Soumya", 2: "Rahul"}
marked_today = set()

# ==============================
# CAMERA CONTROL FLAGS
# ==============================
cam = None
camera_running = False

def start_camera():
    global cam, camera_running
    if not camera_running:
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        time.sleep(1)
        camera_running = True

def stop_camera():
    global cam, camera_running
    if cam and cam.isOpened():
        cam.release()
    camera_running = False

atexit.register(stop_camera)

# ==============================
# VIDEO STREAM
# ==============================
def gen_frames():
    global cam, camera_running

    while True:
        if not camera_running or cam is None:
            time.sleep(0.1)
            continue

        success, frame = cam.read()
        if not success:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]

            try:
                id, confidence = recognizer.predict(face_img)
            except:
                id, confidence = -1, 100

            if confidence < 65 and id in names:
                label = names[id]
                if label not in marked_today:
                    with open("attendance.csv", "a", newline="") as f:
                        writer = csv.writer(f)
                        now = datetime.now()
                        writer.writerow([label, now.date(), now.strftime("%H:%M:%S")])
                    marked_today.add(label)
            else:
                label = "Unknown"

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ==============================
# ROUTES
# ==============================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_cam():
    start_camera()
    return jsonify({"status": "started"})

@app.route('/stop_camera')
def stop_cam():
    stop_camera()
    return jsonify({"status": "stopped"})

@app.route('/attendance')
def attendance():
    records = []
    if os.path.exists("attendance.csv"):
        with open("attendance.csv", "r") as f:
            records = list(csv.reader(f))
    return jsonify(records)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username == "admin" and password == "admin123":
            session['admin'] = True
            return redirect('/admin')
        else:
            return render_template('login.html', error="Invalid Credentials")

    return render_template('login.html')


@app.route('/admin')
def admin_dashboard():
    if not session.get('admin'):
        return redirect('/login')

    total_records = 0
    today_records = 0
    today = str(datetime.now().date())

    if os.path.exists("attendance.csv"):
        with open("attendance.csv") as f:
            rows = list(csv.reader(f))
            total_records = len(rows)
            today_records = sum(1 for r in rows if r[1] == today)

    return render_template(
        "admin.html",
        total=total_records,
        today=today_records
    )


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')


@app.route('/download')
def download():
    if not session.get('admin'):
        return redirect('/login')
    return send_file("attendance.csv", as_attachment=True)


# ==============================
# MAIN
# ==============================
if __name__ == '__main__':
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)

    
