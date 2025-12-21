# face_predictor_cv.py
import cv2
import numpy as np
import pickle
import os

from lbp_face_recognizer import LBPFaceRecognizer 

class OpenCVFacePredictor:
    """
    Handles video capture, face detection (Haar Cascade), and prediction 
    using the loaded LBPFaceRecognizer model.
    """
    
    def __init__(self, model_path="lbp_face_model.pkl", haar_cascade_path="haarcascade_frontalface_default.xml"):
        self.model_path = model_path
        self.haar_cascade_path = haar_cascade_path
        self.recognizer = LBPFaceRecognizer()
        self.face_cascade = None
        self.is_ready = False

        self._initialize_components()

    def _initialize_components(self):
        """Loads the model and the Haar Cascade classifier."""
        
        # 1. Load the trained model
        if not self.recognizer.load_model(self.model_path):
            print("CRITICAL: Failed to load trained model. Check model_path.")
            return

        # 2. Load the face detection classifier
        self.face_cascade = cv2.CascadeClassifier(self.haar_cascade_path)
        if self.face_cascade.empty():
            print(f"CRITICAL: Haar Cascade file not found at {self.haar_cascade_path}.")
            print("Ensure 'haarcascade_frontalface_default.xml' is available.")
            return

        self.is_ready = True
        print("\nFace Predictor initialized and ready.")

    def start_video_prediction(self):
        """Webcam akışını başlatır ve olasılık kontrollü tahmin yapar."""
        if not self.is_ready:
            print("Cannot start prediction: Components failed to load.")
            return

        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        print("\nStarting video prediction. Press 'q' to exit.")
        
        CONFIDENCE_THRESHOLD = 0.60 

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            
            gray_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            
            faces_small = self.face_cascade.detectMultiScale(
                gray_small,
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(20, 20),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 

            for (x_small, y_small, w_small, h_small) in faces_small:
                
                x = int(x_small * 2)
                y = int(y_small * 2)
                w = int(w_small * 2)
                h = int(h_small * 2)
                
                offset_x = int(w * 0.1)
                offset_y = int(h * 0.1)
                
                new_x = x + offset_x
                new_y = y + offset_y
                new_w = w - (2 * offset_x)
                new_h = h - (2 * offset_y)
                
                if new_w > 20 and new_h > 20:
                    face_region_cv = gray_full[new_y:new_y + new_h, new_x:new_x + new_w]
                else:
                    face_region_cv = gray_full[y:y + h, x:x + w]
                
                if face_region_cv.size == 0: continue

                resized_face = cv2.resize(face_region_cv, self.recognizer.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
                
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                resized_face = clahe.apply(resized_face)

                lbp_map = self.recognizer._get_lbp_map(resized_face)
                feature_vector = self.recognizer._get_lbp_histogram(lbp_map)
                
                display_text = "Unknown"
                color = (0, 0, 255) 
                
                if feature_vector is not None:
                    feature_vector = feature_vector.reshape(1, -1)
                    
                    probs = self.recognizer.model.predict_proba(feature_vector)[0]
                    
                    max_prob = np.max(probs)
                    predicted_index = np.argmax(probs)
                    
                    if max_prob > CONFIDENCE_THRESHOLD:
                        name = self.recognizer.label_names[predicted_index]
                        display_text = f"{name} ({max_prob*100:.0f}%)"
                        color = (0, 255, 0) 
                    else:
                        display_text = f"Unknown ({max_prob*100:.0f}%)"
                        

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame, 
                    display_text, 
                    (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7,
                    color, 
                    2
                )
            
            cv2.imshow('LBP Face Recognition Live Feed', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()