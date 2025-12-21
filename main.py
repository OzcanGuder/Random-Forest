import argparse
import os
import sys

# Import the library and the CV module
# Ensure these files are accessible in the Python path
from lbp_face_recognizer import LBPFaceRecognizer 
from face_predictor_cv import OpenCVFacePredictor

# --- Configuration Constants ---
DEFAULT_DATASET_PATH = "./dataset/"
DEFAULT_MODEL_PATH = "./lbp_face_model.pkl"
DEFAULT_HAAR_PATH = "./haarcascade_frontalface_alt2.xml"
# -------------------------------


def parse_arguments():
    """Parses command line arguments for the script."""
    parser = argparse.ArgumentParser(
        description="LBP Face Recognition System (Train or Live Predict)."
    )
    
    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        '--train', 
        action='store_true', 
        help='Execute the model training pipeline.'
    )
    action_group.add_argument(
        '--live', 
        action='store_true', 
        help='Execute the live webcam recognition using a pre-trained model.'
    )

    # General Arguments
    parser.add_argument(
        '--data-path', 
        type=str, 
        default=DEFAULT_DATASET_PATH, 
        help=f"Path to the root dataset folder (default: {DEFAULT_DATASET_PATH})"
    )
    parser.add_argument(
        '--model-path', 
        type=str, 
        default=DEFAULT_MODEL_PATH, 
        help=f"Path to save/load the trained model (default: {DEFAULT_MODEL_PATH})"
    )
    parser.add_argument(
        '--haar-path', 
        type=str, 
        default=DEFAULT_HAAR_PATH, 
        help=f"Path to the Haar Cascade XML file (default: {DEFAULT_HAAR_PATH})"
    )
    
    return parser.parse_args()


def main():
    """Main execution function to handle training or live prediction."""
    args = parse_arguments()

    if args.train:
        # --- TRAINING MODE ---
        print("\n--- Starting LBP Model Training ---")
        if not os.path.isdir(args.data_path):
            print(f"Error: Dataset directory not found at {args.data_path}")
            sys.exit(1)
            
        recognizer = LBPFaceRecognizer()
        
        # 
        recognizer.execute_training_pipeline(
            dataset_path=args.data_path,
            model_output_path=args.model_path,
            test_size=0.25
        )
        print("Training complete. Model ready for live recognition.")

    elif args.live:
        # --- LIVE RECOGNITION MODE ---
        print("\n--- Starting Live Webcam Recognition ---")
        if not os.path.exists(args.model_path):
            print(f"Error: Model file not found at {args.model_path}")
            print("Please run the script with --train first, or check the model path.")
            sys.exit(1)
            
        if not os.path.exists(args.haar_path):
            print(f"Error: Haar Cascade file not found at {args.haar_path}")
            sys.exit(1)
            
        predictor = OpenCVFacePredictor(
            model_path=args.model_path, 
            haar_cascade_path=args.haar_path
        )
        
        predictor.start_video_prediction()
        
    else:
        print("Invalid operation. Use --train or --live.")


if __name__ == '__main__':
    main()