# Rubber DRC Prediction Model

A deep learning project designed to predict the Dry Rubber Content (DRC) of rubber using image and numerical data. This repository includes complete pipelines for data preprocessing, model training, evaluation, and a graphical user interface (GUI) for real-time predictions.

## Features

*   **Deep Learning Models:** PyTorch-based neural networks for predicting DRC values accurately.
*   **Data Processing:** Automated dataset splitting and preprocessing (`dataset.py`, `preprocess.py`, `split_dataset.py`).
*   **Training & Evaluation:** Scripts to train standard and mobile-optimized architectures (`train.py`, `evaluate.py`, `evaluate_mobile.py`).
*   **Graphical Interface:** A user-friendly prediction GUI built for rapid and easy inference (`predict_gui.py`).
*   **Background Removal:** Uses `rembg` for isolating subjects in image data to improve model robustness.
*   **Comprehensive Output:** Detailed evaluation metrics and visualizations tracking model accuracy and error distributions.

## Requirements

Ensure you have Python 3.8+ installed. The primary dependencies are:
*   `torch` (PyTorch)
*   `torchvision`
*   `numpy`
*   `pandas`
*   `scikit-learn`
*   `Pillow`
*   `rembg`
*   `matplotlib`

*Note: For GPU acceleration on Windows, it is highly recommended to install PyTorch with CUDA support beforehand.*

To install all required packages, run:
```bash
pip install -r requirements.txt
```

## Usage

1.  **Prepare your dataset:** Follow the data processing steps using `split_dataset.py` and `preprocess.py`.
2.  **Train the model:** Run `train.py` to train the deep learning model on your dataset.
3.  **Evaluate performance:** Use `evaluate.py` or `evaluate_mobile.py` to generate metrics and plots in the `eval_output/` directories.
4.  **Run inferences:** Start the GUI with `python predict_gui.py` to make real-time predictions, or use `inference.py` for batch processing via command line.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
