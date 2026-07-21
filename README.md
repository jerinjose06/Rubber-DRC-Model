# Rubber DRC Prediction Model

Determining the exact Dry Rubber Content (DRC) of natural rubber latex has traditionally been a tedious, time-consuming laboratory process. This project solves that bottleneck by applying Deep Learning to predict the DRC percentage directly from images of rubber samples.

This repository includes the complete pipeline: data preprocessing, model training, evaluation metrics, and a blazing-fast web application for real-time inference.

## Features

*   **Deep Learning Models:** PyTorch-based neural networks optimized for predicting DRC values accurately from image data.
*   **Web Application Interface:** A premium, glassmorphism-styled web frontend built with Vanilla HTML/JS/CSS, powered by a fast **FastAPI** backend for immediate drag-and-drop predictions.
*   **Robust Inference:** Implements 12-view Test-Time Augmentation (TTA) to ensure predictions are highly reliable regardless of image orientation.
*   **Data Processing:** Automated dataset splitting and preprocessing scripts (`dataset.py`, `preprocess.py`, `split_dataset.py`).
*   **Training & Evaluation:** Scripts to train standard and mobile-optimized architectures (`train.py`, `evaluate.py`).
*   **Background Removal:** Leverages `rembg` for isolating subjects in image data to improve model robustness.

## Requirements

Ensure you have Python 3.8+ installed. The primary dependencies are:
*   `torch` & `torchvision` (PyTorch)
*   `fastapi`, `uvicorn`, `python-multipart` (Web Server)
*   `numpy`, `pandas`, `scikit-learn`
*   `Pillow`, `rembg`, `matplotlib`

*Note: For GPU acceleration on Windows, it is highly recommended to install PyTorch with CUDA support beforehand.*

To install all required packages, run:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Running the Web Application (Recommended)
The easiest way to use the model is through the beautiful web interface.
```bash
# Start the FastAPI server
uvicorn app:app --reload
```
Open your browser and navigate to **http://localhost:8000**. You can drag and drop your rubber latex images to get real-time DRC percentage predictions.

### 2. Training the Model
If you want to train the model from scratch on your own dataset:
1.  **Prepare your dataset:** Follow the data processing steps using `split_dataset.py` and `preprocess.py`.
2.  **Train the model:** Run `train.py` to train the deep learning model.
3.  **Evaluate performance:** Use `evaluate.py` or `evaluate_mobile.py` to generate metrics and plots in the `eval_output/` directories.

### 3. Desktop GUI Alternative
You can also run the legacy desktop GUI using Tkinter:
```bash
python predict_gui.py
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
