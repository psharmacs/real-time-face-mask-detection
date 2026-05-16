# Real-Time Face Mask Detection using CNN

A real-time face mask detection system built using a custom CNN model trained on Google Colab and deployed locally using OpenCV and MediaPipe.

---

## Features

- Real-time webcam-based face mask detection
- Custom CNN model trained from scratch
- MediaPipe face detection integration
- Live confidence score display
- OpenCV visualization
- Improved face tracking and smoother predictions

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- MediaPipe
- NumPy
- Google Colab

---

## Project Structure

```bash
Real-Time-Face-Mask-Detection/
│
├── screenshots/
├── realtime_mask_detection.py
├── fmd_training_module.ipynb
├── mask_detector.keras
├── requirements.txt
└── README.md
```

---

## Model Training

The CNN model was trained on Google Colab using a face mask dataset containing:
- With Mask images
- Without Mask images

### Training Details

- Image Size: 128x128
- Epochs: 20
- Batch Size: 32
- Data Augmentation Used
- EarlyStopping implemented to reduce overfitting

### Results

- Validation Accuracy: ~97%
- Validation Loss: ~0.08 to 0.10

---

## Challenges Faced

During development, several real-world issues were encountered:

- Face box flickering
- False detections
- Side-angle detection problems
- Low-light instability
- Overfitting during training

### Improvements Added

- MediaPipe face detection
- Confidence smoothing
- Data augmentation
- EarlyStopping callback

---

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the project

```bash
python realtime_mask_detection.py
```

---

## Screenshots

### Mask Detection

![Mask Detection](mask_detection_5.png)

### No Mask Detection

![No Mask Detection](no_mask_detection_1.png)

---

## Future Improvements

- MobileNetV2 integration
- Better low-light robustness
- Multi-face optimization
- Web deployment using Flask or Streamlit
- Improved side-angle detection

---

## Author

Prakhar Sharma