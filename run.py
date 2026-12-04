import tensorflow as tf
import keras
import matplotlib.pyplot as plt
from pathlib import Path
from model import Model
import os
import numpy as np
import tkinter as tk
from tkinter import filedialog
from PIL import Image
from PIL import ImageOps
import sys

IMAGE_DIR = Path('/Users/kcavalli/Library/CloudStorage/OneDrive-SouthOrangetownCentralSchoolDistrict/datasets')
H = 224
W = 224
batch_size = 32

global model
model = Model(IMAGE_DIR, H, W, batch_size)

model.comp()

model_weight_path = 'lung_cancer.keras'
if os.path.exists(model_weight_path):
    print("Loading pre-trained model weights from disk...")
    from model import categorical_focal_loss
    custom_loss = categorical_focal_loss(gamma=2.5, alpha=1.0)
    model.keras_model = tf.keras.models.load_model(
        model_weight_path, 
        custom_objects={'focal_loss_fixed': custom_loss},
        safe_mode=False
    )
else:
    raise FileNotFoundError(f"Missing weights file at {model_weight_path}. Run train.py first!")

test_path = Path(model.data_dir) / 'test'
test_dataset = tf.keras.utils.image_dataset_from_directory(
        str(test_path),
        image_size=(H, W), 
        batch_size=batch_size,         
        label_mode='categorical',
        shuffle=True,          
    )

categories = sorted(test_dataset.class_names)
model.class_names = categories 

using=True
print(f"Verified App Class Order Evaluation: {model.class_names}")
run_type = input("What would you like to test?\n1. Test dataset\n2. Uploaded Image\n3. Nevermind\nEnter here: ")
while using==True:
    if run_type == "1":
        for img_batch, lbl_batch in test_dataset.take(1):
            images = img_batch[:10]       
            true_labels = lbl_batch[:10]   
            break

        predictions = model.predict(tf.convert_to_tensor(images))
        predicted_classes = np.argmax(predictions, axis=-1)
        actual_classes = np.argmax(true_labels.numpy(), axis=-1)

        print("\n--- AI Model Prediction Results ---")
        for i in range(len(predicted_classes)):
            p_idx = predicted_classes[i]
            t_idx = actual_classes[i]
            print(f"Image {i+1}:")
            print(f"  Predicted Class: {categories[p_idx]}")
            print(f"  Actual Class:    {categories[t_idx]}")
            print("-" * 30)

        model.grad_cam(images)
        break
    if run_type== "2":
        print("Upload an image for evaluation:")
        root = tk.Tk()
        root.withdraw()

        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.gif *.bmp")]
        )
        if file_path:
            img = Image.open(file_path)
            print(f"Loaded: {file_path} ({img.size})")
            resized_img=ImageOps.fit(img, (224,224))
        else:
                print("No image selected.")

        prediction = model.predict(tf.convert_to_tensor(resized_img))
        predicted_class = np.argmax(prediction, axis=-1)[0]
        print(f"  Predicted Class: {categories[predicted_class]}")
        model.grad_cam(resized_img)
        again=input("\nContinue?\nY/N: ")
        if again=="Y" or "yes" or "y" or "Yes":
            using=True
        if again=="N" or "no" or "n" or "No":
            using=False
        else: 
            print("\n Invalid Selection")
            again=input("\nContinue?\nY/N: ")
        break
    if run_type=="3":
        SystemExit
    else:
        print("\nInvalid Selection")
        run_type = input("What would you like to test?\n1. Test dataset\n2. Uploaded Image\n3. Nevermind\nEnter here: ")
   