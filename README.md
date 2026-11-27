# Driver Distraction Detection System

A computer vision project that looks at a picture (or live video) of a driver and tells
what the driver is doing: driving safely, texting, talking on the phone, drinking, etc.
It uses **OpenCV** for image processing and **PyTorch** for the deep-learning model.

---

## 1. What is inside

```
driver-distraction-detection/
├── README.md
├── requirements.txt
├── data/
│   └── train/                  <- put the dataset here (folders c0 ... c9)
├── outputs/                    <- models, graphs and reports get saved here
└── src/
    ├── config.py               settings, class names
    ├── preprocessing.py        OpenCV: resize, blur, CLAHE, augmentation
    ├── features.py             OpenCV: HOG, colour histogram, edge features
    ├── dataset.py              loading images + train/val/test split
    ├── model.py                MobileNetV2 / ResNet18 / SimpleCNN
    ├── train.py                trains the deep model
    ├── evaluate.py             accuracy, precision, recall, F1, confusion matrix
    ├── classical_baseline.py   HOG features + SVM (to compare with deep model)
    ├── predict.py              predict on one image or a folder
    ├── realtime.py             webcam / video monitoring with ALERT
    └── make_dummy_data.py      makes a small FAKE dataset to test the code
```

## 2. Setup

Python 3.9 or newer is needed.

```bash
cd driver-distraction-detection
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

## 3. Get the dataset

Use the **State Farm Distracted Driver Detection** dataset from Kaggle
(about 22,400 labelled images, 10 classes, 26 different drivers).

```bash
pip install kaggle
kaggle competitions download -c state-farm-distracted-driver-detection
```
(You need to accept the competition rules on Kaggle and put your `kaggle.json` API key in place first.)
You can also download it manually from the Kaggle website.

Unzip so that it looks like this:

```
data/train/c0/img_*.jpg
data/train/c1/img_*.jpg
...
data/train/c9/img_*.jpg
data/driver_imgs_list.csv          <- optional, but recommended (see below)
```

`driver_imgs_list.csv` tells which driver is in which photo. If it is present, the code
splits **driver-wise**: one person never appears in both training and test data. This is
important, because otherwise the model just remembers faces/clothes and the accuracy looks
fake-high. If the file is missing, a normal stratified random split is used.

### Classes

| Code | Meaning |
|------|---------|
| c0 | Safe driving |
| c1 | Texting - right hand |
| c2 | Talking on phone - right hand |
| c3 | Texting - left hand |
| c4 | Talking on phone - left hand |
| c5 | Operating the radio |
| c6 | Drinking |
| c7 | Reaching behind |
| c8 | Hair and makeup |
| c9 | Talking to passenger |

### No dataset yet? Test the code first

```bash
python -m src.make_dummy_data --per-class 40
```
This makes 400 simple fake pictures so you can check that everything runs. The accuracy on
fake data means nothing for your report. Delete the folders `data/train/c*` and the CSV
before putting the real dataset.

## 4. Run it

```bash
# 1) Train the deep-learning model (MobileNetV2 by default)
python -m src.train --epochs 10

# 2) Evaluate on the held-out test set
python -m src.evaluate

# 3) (Optional) Classical baseline: HOG + SVM, to compare in the report
python -m src.classical_baseline

# 4) Predict on an image or a folder
python -m src.predict --input path/to/image.jpg
python -m src.predict --input path/to/folder --save-annotated

# 5) Real-time monitoring (webcam, press q to quit)
python -m src.realtime
python -m src.realtime --source video.mp4 --output outputs/result.mp4 --no-display
```

Useful options for `train.py`:

| Option | Meaning |
|--------|---------|
| `--model mobilenet_v2 / resnet18 / simple_cnn` | which network |
| `--epochs 10` | how many passes over the training data |
| `--batch-size 32` | images per step (reduce if memory error) |
| `--lr 0.001` | learning rate |
| `--freeze-epochs 2` | first N epochs train only the last layer |
| `--max-per-class 300` | use fewer images per class for quick tests |
| `--workers 0` | set to 0 on Windows if the data loader gives errors |

Run all commands from the project root folder (the one that contains `src/`).
If there is no GPU (Graphics Processing Unit), training on CPU (Central Processing Unit)
still works but is slow: use `--max-per-class 300 --epochs 5` or the `simple_cnn` model.

Files created in `outputs/`:

- `best_model.pt` – best trained model (by validation accuracy)
- `splits.json` – exactly which images are in train / val / test
- `history.json`, `training_curves.png` – loss and accuracy graphs
- `metrics.json`, `classification_report.txt` – accuracy, precision, recall, F1
- `confusion_matrix.png`, `per_class_f1.png` – result graphs
- `svm_baseline.joblib`, `baseline_*` – classical baseline results

## 5. How the pipeline works

1. **Image preprocessing (OpenCV)** – `preprocessing.py`
   - Resize to 224 x 224 (network needs a fixed size).
   - Gaussian blur 3 x 3 (removes small noise).
   - **CLAHE** (Contrast Limited Adaptive Histogram Equalization) on the lightness channel
     of the LAB colour space – fixes bad lighting (dark cabin, sun glare, shadows).
   - BGR to RGB (OpenCV reads BGR, PyTorch models expect RGB), then normalise with ImageNet mean/std.
   - **Augmentation** (training only): small rotation, shift, zoom, brightness/contrast change, noise.
     **No horizontal flip**, because flipping swaps left-hand and right-hand classes (c1 <-> c3, c2 <-> c4).
2. **Feature extraction (OpenCV)** – `features.py` (for the classical baseline)
   - **HOG** (Histogram of Oriented Gradients): shape and edge directions (hands, phone, posture).
   - **HSV colour histogram** (Hue, Saturation, Value): colour distribution.
   - **Canny edge density** on a 4 x 4 grid: how much detail is in each part of the picture.
3. **Classification (deep learning)** – `model.py`, `train.py`
   - **Transfer learning**: start from MobileNetV2 trained on ImageNet, replace the last layer with 10 outputs.
   - First 2 epochs only the new layer learns (backbone frozen), then the whole network is fine-tuned.
   - Loss: cross-entropy with label smoothing 0.1. Optimizer: AdamW. Scheduler: cosine annealing.
   - Early stopping if validation accuracy does not improve for 5 epochs.
4. **Evaluation** – `evaluate.py`
   - Accuracy, macro precision, macro recall, macro F1-score, per-class report, confusion matrix.
   - Extra binary view: *distracted vs safe* (all of c1–c9 vs c0), which is what matters for a warning system.
5. **Real-time use** – `realtime.py`
   - Probabilities are averaged over the last 5 frames (no flickering).
   - If the driver is distracted for 8 frames in a row, a red ALERT is shown.

## 6. Important terms (full forms)

| Term | Full form / meaning |
|------|---------------------|
| CNN | Convolutional Neural Network |
| CLAHE | Contrast Limited Adaptive Histogram Equalization |
| HOG | Histogram of Oriented Gradients |
| SVM | Support Vector Machine |
| PCA | Principal Component Analysis (reduces feature count) |
| HSV | Hue, Saturation, Value (colour space) |
| LAB | Lightness, A (green-red), B (blue-yellow) colour space |
| ReLU | Rectified Linear Unit |
| F1-score | Harmonic mean of precision and recall = 2PR / (P + R) |
| Precision | TP / (TP + FP) – of all predicted as this class, how many were right |
| Recall | TP / (TP + FN) – of all real members of this class, how many were found |
| Accuracy | (TP + TN) / total predictions |
| Transfer learning | Re-using a network trained on a big dataset (ImageNet) for a new task |
| Overfitting | Model learns training data too well and fails on new data |
| Data leakage | Test information sneaking into training (e.g. same driver in both) |
| Epoch | One full pass over the training data |
| Batch size | Number of images processed in one step |

## 7. Possible viva questions (with short answers)

1. **Why transfer learning?** Dataset is small compared with ImageNet; pretrained layers already know edges, shapes and textures, so training is faster and more accurate.
2. **Why no horizontal flip?** It changes the label (left hand <-> right hand classes).
3. **Why split by driver?** To avoid data leakage; the same driver in train and test makes accuracy look too high.
4. **Why CLAHE?** Cabin lighting changes a lot; CLAHE improves local contrast without over-brightening.
5. **Why accuracy alone is not enough?** Use precision, recall, F1 and the confusion matrix to see which classes get confused (e.g. c1 vs c3, c2 vs c4).
6. **Why MobileNetV2?** Small and fast, so it can run in real time even on a laptop CPU or an embedded device.
7. **What does the confusion matrix show?** Rows = true class, columns = predicted class; diagonal = correct predictions.
8. **How to reduce false alarms?** Frame smoothing, confidence threshold, and a minimum number of consecutive distracted frames.

## 8. Ideas to extend the project

- Add Grad-CAM (Gradient-weighted Class Activation Mapping) to show which part of the image the model looked at.
- Add face / hand detection (e.g. MediaPipe) as a second signal.
- Export to ONNX (Open Neural Network Exchange) for faster deployment.
- Train with a different backbone (EfficientNet) and compare in the report.

## 9. Troubleshooting

- **`No images found`** – check that images are in `data/train/c0` ... `c9` and you run from the project root.
- **Pretrained weights cannot download** – code falls back to random weights with a warning; or use `--model simple_cnn`.
- **Windows DataLoader error** – add `--workers 0`.
- **Webcam does not open** – try `--source 1`, or use a video file.
- **Out of memory** – lower `--batch-size` (16 or 8).
