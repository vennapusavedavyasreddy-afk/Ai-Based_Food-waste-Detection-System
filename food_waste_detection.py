!pip install tensorflow opencv-python matplotlib scikit-learn

import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

model = MobileNetV2(weights='imagenet')
print("Food Waste Classifier Model Loaded Successfully!")

print("Please upload an image of food waste:")
uploaded = files.upload()

image_path = list(uploaded.keys())[0]

img_raw = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (224, 224))

x = np.expand_dims(img_resized, axis=0)
x = preprocess_input(x)

preds = model.predict(x)
top_predictions = decode_predictions(preds, top=3)[0]

gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
waste_pixel_count = np.sum(thresh > 0)
total_pixel_count = thresh.shape[0] * thresh.shape[1]
waste_coverage_pct = (waste_pixel_count / total_pixel_count) * 100

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
plt.title("Original Food Waste")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(thresh, cmap='gray')
plt.title("Detected Waste Region")
plt.axis("off")

plt.show()

print("=" * 45)
print("       FOOD WASTE SYSTEM ANALYSIS REPORT     ")
print("=" * 45)
print(f"Top Identified Item : {top_predictions[0][1].replace('_', ' ').title()}")
print(f"Confidence Score    : {top_predictions[0][2]*100:.2f}%")
print(f"Estimated Waste Area: {waste_coverage_pct:.2f}% of plate/container")
print("-" * 45)
print("Actionable Recommendation:")

if waste_coverage_pct > 40:
    print("High Waste Detected! Recommend reducing portion sizes by 25% for this menu item.")
else:
    print("Moderate/Low Waste. Waste level is within acceptable threshold.")

print("=" * 45)
