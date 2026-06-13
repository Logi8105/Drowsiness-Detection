from flask import Flask, render_template, Response
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

app = Flask(__name__)

# --- Load Models and Initializations ---
print("[INFO] Loading eye state model...")
model = load_model('bestModel.h5')

print("[INFO] Initializing MediaPipe FaceMesh...")
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils # For drawing landmarks
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))

# Initialize FaceMesh with a slightly lower confidence to be more robust
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                  min_detection_confidence=0.5, 
                                  min_tracking_confidence=0.5)

# --- Constants and Variables ---
LEFT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

STATUS_COUNTER = 0
CONSECUTIVE_FRAMES_THRESHOLD = 20

def preprocess_eye_for_model(eye_roi):
    """
    Preprocesses a single cropped eye image to perfectly match the notebook's input.
    """
    # CRITICAL FIX: Replicating the notebook's exact normalization
    # 1. Ensure the array is float
    eye_roi = eye_roi.astype(np.float32)
    
    # 2. Perform min-max scaling on the cropped eye
    # This ensures the pixel values are scaled between 0 and 1 *relative to the crop*
    min_val = np.min(eye_roi)
    max_val = np.max(eye_roi)
    if max_val > min_val:
        eye_roi = (eye_roi - min_val) / (max_val - min_val)

    # 3. The notebook then did another / 255.0
    eye_roi = eye_roi / 255.0

    # 4. Resize to 64x64
    eye_roi = cv2.resize(eye_roi, (64, 64))
    
    # 5. Expand dimensions for the model: (1, 64, 64, 1)
    eye_roi = np.expand_dims(eye_roi, axis=0)
    eye_roi = np.expand_dims(eye_roi, axis=-1)
    
    return eye_roi

def generate_frames():
    global STATUS_COUNTER
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        height, width, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        results = face_mesh.process(rgb_frame)

        # SAFETY CHECK: Only proceed if a face is detected
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]

            # DEBUG VISUALIZATION: Draw the mesh on the face
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=drawing_spec)

            # --- PRECISE EYE CROPPING ---
            left_eye_points = np.array([[int(face_landmarks.landmark[i].x * width), int(face_landmarks.landmark[i].y * height)] for i in LEFT_EYE_INDICES])
            right_eye_points = np.array([[int(face_landmarks.landmark[i].x * width), int(face_landmarks.landmark[i].y * height)] for i in RIGHT_EYE_INDICES])

            try:
                # Get bounding box and add padding
                pad = 5
                (ex_l, ey_l, ew_l, eh_l) = cv2.boundingRect(left_eye_points)
                (ex_r, ey_r, ew_r, eh_r) = cv2.boundingRect(right_eye_points)
                
                # ROBUST CROPPING
                left_eye_roi = gray_frame[ey_l-pad:ey_l+eh_l+pad, ex_l-pad:ex_l+ew_l+pad]
                right_eye_roi = gray_frame[ey_r-pad:ey_r+eh_r+pad, ex_r-pad:ex_r+ew_r+pad]
                
                if left_eye_roi.size == 0 or right_eye_roi.size == 0:
                    continue

                # Predict for each eye
                left_pred = model.predict(preprocess_eye_for_model(left_eye_roi))[0][0]
                right_pred = model.predict(preprocess_eye_for_model(right_eye_roi))[0][0]
                avg_prediction = (left_pred + right_pred) / 2.0
                
                is_closed = avg_prediction < 0.5

                # --- Temporal Smoothing and Display ---
                if is_closed:
                    STATUS_COUNTER += 1
                    label = "Eyes Closed"
                    color = (0, 0, 255) # Red
                else:
                    STATUS_COUNTER = 0
                    label = "Eyes Open"
                    color = (0, 255, 0) # Green

                if STATUS_COUNTER >= CONSECUTIVE_FRAMES_THRESHOLD:
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                
                cv2.putText(frame, label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, f"Conf: {avg_prediction:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            except Exception as e:
                # This will catch errors if the eye crop goes out of bounds
                # print(f"Error during cropping/prediction: {e}")
                pass

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
    face_mesh.close()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
