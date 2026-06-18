import os
import base64
import json
import numpy as np
import cv2
import mediapipe as mp
import firebase_admin
from firebase_admin import credentials, firestore
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Determine absolute file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'face_landmarker.task')
FIREBASE_KEY_PATH = os.path.join(BASE_DIR, 'firebase-key.json')

db = None
users_ref = None


def init_firestore():
    global db, users_ref

    if db is not None and users_ref is not None:
        return True

    firebase_key_json = os.environ.get('FIREBASE_KEY_JSON')

    try:
        if firebase_key_json:
            cred_data = json.loads(firebase_key_json)
            cred = credentials.Certificate(cred_data)
        elif os.path.exists(FIREBASE_KEY_PATH):
            cred = credentials.Certificate(FIREBASE_KEY_PATH)
        else:
            print("Firebase credentials not configured. Set FIREBASE_KEY_JSON or include firebase-key.json.")
            return False

        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)

        db = firestore.client()
        users_ref = db.collection('registered_faces')
        return True
    except Exception as exc:
        print(f"Firebase initialization failed: {exc}")
        db = None
        users_ref = None
        return False

# ☁️ Initialize Firebase Firestore
init_firestore()

# Read the MediaPipe model directly into memory buffer
try:
    with open(MODEL_PATH, "rb") as f:
        model_buffer = f.read()
except Exception as e:
    raise e

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_buffer=model_buffer),
    running_mode=VisionRunningMode.IMAGE
)
landmarker = FaceLandmarker.create_from_options(options)

def decode_base64_image(image_data):
    try:
        if "," in image_data:
            image_data = image_data.split(",")[1]
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception as e:
        return None

def extract_face_vector(rgb_img):
    if rgb_img is None:
        return None

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    detection_result = landmarker.detect(mp_image)
    if not detection_result.face_landmarks:
        return None
    
    landmarks = detection_result.face_landmarks[0]
    coords = []
    for lm in landmarks:
        coords.extend([lm.x, lm.y, lm.z])
        
    coords = np.array(coords)
    mean = np.mean(coords.reshape(-1, 3), axis=0)
    centered = coords.reshape(-1, 3) - mean
    std = np.std(centered)
    if std > 0:
        centered /= std
        
    return centered.flatten().tolist()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['POST'])
def register():
    data = request.json
    username = data.get('username', '').strip()
    image_data = data.get('image')

    if not init_firestore():
        return jsonify({"status": "error", "message": "Firebase is not configured on this deployment."}), 503

    if not username or not image_data:
        return jsonify({"status": "error", "message": "Missing details."}), 400

    # Check cloud database if user already exists
    doc = users_ref.document(username).get()
    if doc.exists:
        return jsonify({"status": "error", "message": "Username already exists in cloud database!"}), 400

    rgb_img = decode_base64_image(image_data)
    face_vector = extract_face_vector(rgb_img)
    if face_vector is None:
        return jsonify({"status": "error", "message": "No face detected. Look directly at the camera."}), 400

    # ☁️ Save face vector to Firebase Cloud Database
    users_ref.document(username).set({
        'username': username,
        'face_vector': face_vector
    })

    return jsonify({"status": "success", "message": f"User '{username}' registered permanently to Cloud!"})

@app.route('/verify', methods=['POST'])
def verify():
    data = request.json
    image_data = data.get('image')

    if not init_firestore():
        return jsonify({"status": "error", "message": "Firebase is not configured on this deployment."}), 503

    rgb_img = decode_base64_image(image_data)
    live_vector = extract_face_vector(rgb_img)
    if live_vector is None:
        return jsonify({"status": "error", "message": "No face detected."}), 400

    live_vector = np.array(live_vector)
    MATCH_THRESHOLD = 7.5  

    # ☁️ Download all registered face profiles from cloud to perform matching
    docs = users_ref.stream()
    
    for doc in docs:
        user_data = doc.to_dict()
        stored_vector = np.array(user_data['face_vector'])
        username = user_data['username']
        
        distance = np.linalg.norm(live_vector - stored_vector)
        print(f"Cloud Match Check -> Distance vs {username}: {distance}")

        if distance < MATCH_THRESHOLD:
            return jsonify({
                "status": "success", 
                "match": True, 
                "username": username, 
                "message": f"Face recognized! Match found: {username}."
            })

    return jsonify({
        "status": "success", 
        "match": False, 
        "message": "Face clean! You may proceed to register."
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)