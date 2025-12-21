import os
import numpy as np
import pickle
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

class LBPFaceRecognizer:
    """
    A Face Recognition system utilizing Local Binary Patterns (LBP) 
    for feature extraction and a Random Forest Classifier for classification.
    """

    def __init__(self, image_size=(128, 128), lbp_grid_size=8, n_estimators=150, random_state=42):
        """
        Initializes the recognizer with configuration parameters.
        
        :param image_size: Tuple (width, height) to resize input images.
        :param lbp_grid_size: Number of grids (NxN) to divide the LBP map for histogram calculation.
        :param n_estimators: Number of trees in the Random Forest model.
        :param random_state: Seed for reproducibility.
        """
        self.IMAGE_SIZE = image_size
        self.LBP_GRID_SIZE = lbp_grid_size
        self.RANDOM_STATE = random_state
        # lbp_face_recognizer.py içinde __init__ metodunu güncelle

        self.model = RandomForestClassifier(
            n_estimators=400,          
            max_depth=15,              
            min_samples_split=10,      
            min_samples_leaf=4,        
            class_weight='balanced',   
            criterion='gini',
            random_state=random_state, 
            n_jobs=-1 
        )
        self.label_names = []

    # --- Feature Extraction Methods ---

    def _prepare_image(self, file_path):
        """Opens an image, converts it to grayscale, and resizes it."""
        try:
            img = cv2.imread(file_path)
            if img is None:
                print(f"Warning: Could not read {file_path}")
                return None
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            cascade_path = 'haarcascade_frontalface_alt2.xml'
            face_cascade = cv2.CascadeClassifier(cascade_path)
            
            if face_cascade.empty():
                print("Error: Cascade file not found. Check cv2 installation.")
                return None

            faces = face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=4, 
                minSize=(30, 30)
            )

            if len(faces) > 0:
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                (x, y, w, h) = faces[0]

                offset_x = int(w * 0.1)
                offset_y = int(h * 0.1)
                
                new_x = x + offset_x
                new_y = y + offset_y
                new_w = w - (2 * offset_x)
                new_h = h - (2 * offset_y)
                
                if new_w > 20 and new_h > 20:
                    face_img = gray[new_y:new_y+new_h, new_x:new_x+new_w]
                else:
                    face_img = gray[y:y+h, x:x+w]
            else:
                print(f"Note: No face detected in {file_path}, using full image.")
                face_img = gray

            face_resized = cv2.resize(face_img, self.IMAGE_SIZE, interpolation=cv2.INTER_AREA)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            final_img = clahe.apply(face_resized)

            return final_img

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None

    def _get_lbp_map(self, image):
        """
        Takes an image matrix and returns the LBP (Local Binary Patterns) map.
        
        """
        h, w = image.shape
        lbp_image = np.zeros((h - 2, w - 2), dtype=np.uint8)

        for y in range(1, h - 1):
            for x in range(1, w - 1):
                center = image[y, x]
                binary_code = 0
                
                if image[y-1, x-1] >= center: binary_code += 128 
                if image[y-1, x]   >= center: binary_code += 64  
                if image[y-1, x+1] >= center: binary_code += 32  
                if image[y, x+1]   >= center: binary_code += 16  
                if image[y+1, x+1] >= center: binary_code += 8   
                if image[y+1, x]   >= center: binary_code += 4   
                if image[y+1, x-1] >= center: binary_code += 2   
                if image[y, x-1]   >= center: binary_code += 1   
                
                lbp_image[y-1, x-1] = binary_code 
                
        return lbp_image

    def _get_lbp_histogram(self, lbp_image):
        """
        Divides the LBP map into a grid and computes the concatenated histogram 
        (the feature vector).
        """
        y_step = lbp_image.shape[0] // self.LBP_GRID_SIZE
        x_step = lbp_image.shape[1] // self.LBP_GRID_SIZE
        
        all_histograms = []

        for y in range(self.LBP_GRID_SIZE):
            for x in range(self.LBP_GRID_SIZE):
                grid_region = lbp_image[y*y_step:(y+1)*y_step, x*x_step:(x+1)*x_step]
                
                hist, _ = np.histogram(grid_region.ravel(), bins=256, range=(0, 256))
                
                all_histograms.append(hist)
        
        return np.concatenate(all_histograms)
        
    def extract_features(self, image_path):
        """Extracts the LBP histogram feature vector from a single image."""
        img_array = self._prepare_image(image_path)
        if img_array is None:
            return None
            
        lbp_map = self._get_lbp_map(img_array)
        histogram_vector = self._get_lbp_histogram(lbp_map)
        return histogram_vector

    # --- Training and Evaluation Methods ---
    
    def load_dataset(self, dataset_path, test_size=0.25):
        """
        Loads and processes images from the dataset folder.
        The folder structure is assumed to be: dataset_path/person_name/images.
        """
        X_data = [] # Features (LBP Histograms)
        y_data = [] # Labels (Person Index)
        self.label_names = []
        
        print(f"Loading dataset from '{dataset_path}'...")

        for label_index, name in enumerate(sorted(os.listdir(dataset_path))):
            folder_path = os.path.join(dataset_path, name)
            
            if os.path.isdir(folder_path):
                self.label_names.append(name)
                print(f"  Processing '{name}' (Label: {label_index})...")
                
                for file_name in os.listdir(folder_path):
                    if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        full_file_path = os.path.join(folder_path, file_name)
                        
                        histogram_vector = self.extract_features(full_file_path)
                        
                        if histogram_vector is not None:
                            X_data.append(histogram_vector)
                            y_data.append(label_index)

        X = np.array(X_data)
        y = np.array(y_data)
        
        if len(X) == 0:
            print("No valid image data found.")
            return None, None, None, None
            
        print(f"Dataset prepared. Total {len(X)} samples found.")
        print(f"Individuals found: {self.label_names}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.RANDOM_STATE, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
        return X_train, X_test, y_train, y_test

    def train(self, X_train, y_train):
        """Trains the Random Forest Classifier."""
        print("Training Random Forest model...")
        self.model.fit(X_train, y_train)
        print("Training completed.")

    def evaluate(self, X_test, y_test, save_path="confusion_matrix.png"):
        """Evaluates the model and prints accuracy, saving the confusion matrix."""
        if X_test is None or y_test is None or len(X_test) == 0:
            print("Evaluation skipped: No test data provided.")
            return 
            
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print("\n--- MODEL EVALUATION RESULTS ---")
        print(f"Test Accuracy: {accuracy * 100:.2f}%")

        # Plot Confusion Matrix
        print("Creating and saving Confusion Matrix...")
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(10, 7))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.label_names, 
                    yticklabels=self.label_names)
        
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix')
        plt.savefig(save_path)
        print(f"Plot saved as '{save_path}'.")

    # --- Prediction and Persistence Methods ---
    
    def predict_image(self, image_path):
        """
        Predicts the label for a single input image.
        
        :returns: The predicted person's name (string) or None if prediction fails.
        """
        feature_vector = self.extract_features(image_path)
        
        if feature_vector is None:
            return None

        # Reshape for single prediction
        feature_vector = feature_vector.reshape(1, -1)
        
        # 
        predicted_index = self.model.predict(feature_vector)[0]
        
        return self.label_names[predicted_index]

    def save_model(self, file_path):
        """Saves the trained model and label names to a file."""
        try:
            with open(file_path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'label_names': self.label_names
                }, f)
            print(f"Model successfully saved to {file_path}")
        except Exception as e:
            print(f"Error saving model: {e}")

    def load_model(self, file_path):
        """Loads a trained model and label names from a file."""
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.label_names = data['label_names']
            print(f"Model successfully loaded from {file_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
        
    def execute_training_pipeline(self, dataset_path, model_output_path, test_size=0.25):
        """Runs the complete training and saving process."""
        X_train, X_test, y_train, y_test = self.load_dataset(
            dataset_path=dataset_path, 
            test_size=test_size
        )
        
        if X_train is not None:
            self.train(X_train, y_train)
            self.evaluate(X_test, y_test, save_path="face_recognition_cm.png")
            self.save_model(model_output_path)