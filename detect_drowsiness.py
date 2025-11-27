import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

model = load_model(r"C:\Users\Chandana N\PycharmProjects\Drowsiness\drowsiness_cnn_model.h5")

IMG_SIZE = 80

mp_face_mesh = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

LEFT_EYE = [33, 160, 159, 133, 153, 144]
RIGHT_EYE = [362, 385, 386, 263, 390, 373]

MOUTH = [61, 291, 13, 14, 81, 178]

cap = cv2.VideoCapture(1)

def crop_region(frame, landmarks, ids):
    h, w, _ = frame.shape
    xs, ys = [], []

    for id in ids:
        x = int(landmarks[id].x * w)
        y = int(landmarks[id].y * h)
        xs.append(x)
        ys.append(y)

    x_min, x_max = min(xs)-10, max(xs)+10
    y_min, y_max = min(ys)-10, max(ys)+10

    return frame[y_min:y_max, x_min:x_max]


with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            for face in results.multi_face_landmarks:

                landmarks = face.landmark

                # Crop eyes and mouth
                left_eye = crop_region(frame, landmarks, LEFT_EYE)
                mouth = crop_region(frame, landmarks, MOUTH)

                try:
                    # Preprocess
                    eye_img = cv2.resize(left_eye, (IMG_SIZE, IMG_SIZE))
                    eye_img = eye_img / 255.0
                    eye_img = np.expand_dims(eye_img, axis=0)

                    mouth_img = cv2.resize(mouth, (IMG_SIZE, IMG_SIZE))
                    mouth_img = mouth_img / 255.0
                    mouth_img = np.expand_dims(mouth_img, axis=0)

                    eye_pred = np.argmax(model.predict(eye_img))
                    mouth_pred = np.argmax(model.predict(mouth_img))

                    # Display prediction
                    if eye_pred == 1:
                        cv2.putText(frame, "EYES CLOSED", (40, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                    1, (0, 0, 255), 3)
                    else:
                        cv2.putText(frame, "EYES OPEN", (40, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                    1, (0, 255, 0), 3)

                    if mouth_pred == 2:
                        cv2.putText(frame, "YAWNING", (40, 100), cv2.FONT_HERSHEY_SIMPLEX,
                                    1, (0, 0, 255), 3)
                    else:
                        cv2.putText(frame, "MOUTH CLOSED", (40, 100), cv2.FONT_HERSHEY_SIMPLEX,
                                    1, (0, 255, 0), 3)

                except:
                    pass

        cv2.imshow("Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()