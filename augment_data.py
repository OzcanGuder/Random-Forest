# augment_data.py
import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance

def augment_dataset(dataset_path):
    print(f"Duplicating data: {dataset_path}")
    
    for person_name in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_path):
            continue
            
        print(f" Creating data for > {person_name}...")
        images = [f for f in os.listdir(person_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        for img_name in images:
            img_path = os.path.join(person_path, img_name)
            
            try:
                img = Image.open(img_path)
            except:
                continue
                
            img_flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
            save_name = f"aug_flip_{img_name}"
            img_flipped.save(os.path.join(person_path, save_name))
            
            enhancer = ImageEnhance.Brightness(img)
            
            img_dark = enhancer.enhance(0.7)
            img_dark.save(os.path.join(person_path, f"aug_dark_{img_name}"))
            
            img_bright = enhancer.enhance(1.3)
            img_bright.save(os.path.join(person_path, f"aug_bright_{img_name}"))
            
            img_np = np.array(img)
            noise = np.random.normal(0, 5, img_np.shape).astype(np.uint8)
            img_noisy = cv2.add(img_np, noise)
            Image.fromarray(img_noisy).save(os.path.join(person_path, f"aug_noise_{img_name}"))

    print("Dataset duplication ended. Model is ready to train.")

augment_dataset("./dataset")