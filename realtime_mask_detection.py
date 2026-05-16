import cv2
import mediapipe as mp
import numpy as np

from collections import deque

from tensorflow.keras.models import load_model

# =========================
# LOAD TRAINED MODEL
# =========================

model = load_model("mask_detector.keras")

# =========================
# MEDIAPIPE FACE DETECTOR
# =========================

mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_detection = mp_face_detection.FaceDetection(

    model_selection=0,
    min_detection_confidence=0.6

)

# =========================
# START WEBCAM
# =========================

cap = cv2.VideoCapture(0)

# =========================
# IMAGE SIZE
# MUST MATCH TRAINING SIZE
# =========================

IMG_SIZE = 224

# =========================
# PREDICTION SMOOTHING
# =========================

prediction_history = deque(maxlen=10)

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)

    # Get frame dimensions
    h, w, _ = frame.shape

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Improve low-light visibility
    rgb_frame = cv2.convertScaleAbs(
        rgb_frame,
        alpha=1.2,
        beta=20
    )

    # Detect faces
    results = face_detection.process(rgb_frame)

    # If faces found
    if results.detections:

        for detection in results.detections:

            # Get bounding box
            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)

            box_w = int(bbox.width * w)
            box_h = int(bbox.height * h)

            # =========================
            # ADD PADDING
            # =========================

            padding = 30

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)

            x2 = min(w, x + box_w + padding)
            y2 = min(h, y + box_h + padding)

            # Crop face
            face = frame[y1:y2, x1:x2]

            # Avoid empty crops
            if face.size == 0:
                continue

            # Resize
            face = cv2.resize(
                face,
                (IMG_SIZE, IMG_SIZE)
            )

            # Normalize
            face = face.astype("float32") / 255.0

            # Reshape
            face = np.expand_dims(face, axis=0)

            # =========================
            # MODEL PREDICTION
            # =========================

            prediction = model.predict(
                face,
                verbose=0
            )[0][0]

            # =========================
            # SMOOTH PREDICTIONS
            # =========================

            prediction_history.append(prediction)

            smooth_prediction = np.mean(
                prediction_history
            )

            # =========================
            # CLASSIFICATION
            # =========================

            if smooth_prediction > 0.5:

                label = f"NO MASK {smooth_prediction:.2f}"
                color = (0, 0, 255)

            else:

                label = f"MASK {(1-smooth_prediction):.2f}"
                color = (0, 255, 0)

            # =========================
            # DRAW RECTANGLE
            # =========================

            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                color,

                2

            )

            # =========================
            # PUT LABEL
            # =========================

            cv2.putText(

                frame,

                label,

                (x1, y1 - 10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                color,

                2

            )

    # =========================
    # SHOW OUTPUT
    # =========================

    cv2.imshow(

        "Real-Time Face Mask Detection",

        frame

    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# RELEASE
# =========================

cap.release()

cv2.destroyAllWindows()