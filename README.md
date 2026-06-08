# CNN Multi-Class Image Classification

A convolutional neural network for multi-class image classification, trained on the Intel Image Classification dataset. The model classifies natural scene images into 6 categories: buildings, forest, glacier, mountain, sea and street.

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 87.23% |
| Precision | 87.64% |
| Recall | 87.23% |
| F1-Score | 87.17% |

## Model Architecture

Sequential CNN with 4 convolutional blocks (32 → 64 → 128 → 256 filters), each containing Conv2D, Batch Normalization, ReLU, MaxPooling, and Dropout. GlobalAveragePooling followed by a Dense layer (512 neurons) and Softmax output.

## Training

- Dataset: ~25,000 RGB images (150×150px)
- Optimizer: Adam (lr=0.001)
- Batch size: 64, up to 50 epochs with early stopping
- Regularization: Dropout, L2, data augmentation

## Requirements

See `requirements.txt`. Install with:
pip install -r requirements.txt
