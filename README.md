# Liver Segmentation Using MONAI and PyTorch

A complete implementation of liver segmentation using MONAI (Medical Open Network for AI) and PyTorch. This project provides a full pipeline for training 3D UNet models on medical imaging data, specifically designed for liver segmentation but easily adaptable for other organ segmentation tasks.

![Liver Segmentation Output](images/liver_segmentation.PNG)

## Overview

This repository contains a production-ready implementation of medical image segmentation using state-of-the-art deep learning techniques. The project leverages MONAI's medical imaging-specific transforms and PyTorch's flexibility to create an efficient training pipeline for 3D medical images.

## Features

- **3D UNet Architecture**: Implements a 3D convolutional neural network optimized for volumetric medical data
- **Medical Imaging Transforms**: Uses MONAI's specialized transforms for medical image preprocessing
- **Complete Training Pipeline**: Includes data loading, augmentation, training, and evaluation
- **Visualization Tools**: Built-in functions for visualizing training progress and results
- **Flexible Data Handling**: Supports various medical image formats and data structures

## Setup

### Prerequisites
- Python 3.7+
- CUDA-compatible GPU (recommended for training)
- PyTorch with CUDA support

### Installation

```bash
# Clone the repository
git clone https://github.com/pallavpraveen/Liver-disease-detection.git
cd Liver-disease-detection

# Install MONAI
pip install monai

# Install additional dependencies
pip install -r requirements.txt
```

## Project Structure

```
├── train.py              # Main training script
├── utilities.py          # Training utilities and visualization functions
├── preporcess.py         # Data preprocessing and augmentation pipeline
├── testing.ipynb         # Model evaluation and results visualization
├── requirements.txt      # Python dependencies
└── images/               # Output images and visualizations
```

## Usage

### Data Preprocessing

The `preporcess.py` module handles all data preparation tasks:

- **Data Loading**: Supports NIfTI (.nii.gz) medical image formats
- **Spatial Transforms**: Resampling, orientation correction, and spatial normalization
- **Intensity Normalization**: Scales image intensities to appropriate ranges
- **Data Augmentation**: Implements medical imaging-specific augmentations
- **Caching**: Optional data caching for faster training iterations

```python
from preporcess import prepare

# Prepare training and validation data
train_loader, val_loader = prepare(
    data_dir='path/to/your/data',
    spatial_size=[128, 128, 64],  # Target volume dimensions
    cache=True  # Enable data caching
)
```

### Training

The training pipeline is implemented in `train.py` and includes:

- **Model Architecture**: 3D UNet with configurable parameters
- **Loss Functions**: Dice loss and Dice-CE loss options
- **Optimization**: Adam optimizer with configurable learning rate
- **Metrics Tracking**: Dice coefficient and loss monitoring
- **Model Checkpointing**: Automatic saving of best performing models

```bash
# Start training
python train.py
```

Key training parameters:
- **Epochs**: 600 (configurable)
- **Learning Rate**: 1e-5
- **Batch Size**: 1 (due to 3D volume memory constraints)
- **Loss Function**: Dice Loss with sigmoid activation

### Visualization

The `utilities.py` module provides comprehensive visualization capabilities:

- **Patient Visualization**: Display individual slices from training/testing data
- **Training Progress**: Monitor loss and Dice coefficient trends
- **Result Comparison**: Side-by-side comparison of predictions vs. ground truth
- **Slice Navigation**: Interactive slice selection for 3D volumes

```python
from utilities import show_patient, calculate_pixels

# Visualize a patient from the dataset
show_patient(data, SLICE_NUMBER=50, train=True, test=False)

# Calculate pixel distribution for class balancing
pixel_counts = calculate_pixels(data_loader)
```

### Testing and Evaluation

The `testing.ipynb` notebook provides comprehensive model evaluation:

- **Performance Metrics**: Dice coefficient, loss curves, and accuracy measures
- **Result Visualization**: Side-by-side comparison of predictions
- **Error Analysis**: Identify challenging cases and failure modes
- **Model Comparison**: Evaluate different model configurations

![Training and Testing Results](images/graphs.PNG)

## Model Architecture

### 3D UNet Details

The implementation uses a 3D UNet architecture specifically designed for medical imaging:

- **Input Channels**: 1 (grayscale medical images)
- **Output Channels**: 2 (background and foreground segmentation)
- **Network Depth**: 5 levels with skip connections
- **Feature Maps**: [16, 32, 64, 128, 256] channels per level
- **Residual Units**: 2 residual units per level for better gradient flow
- **Normalization**: Batch normalization for stable training

### Key Features

- **3D Convolutions**: Handles volumetric data efficiently
- **Skip Connections**: Preserves fine-grained spatial information
- **Residual Learning**: Improves training stability and convergence
- **Medical Imaging Optimized**: Transforms and loss functions designed for medical data

## Data Requirements

### Input Format
- **Volume Data**: NIfTI format (.nii.gz) with 3D volumes
- **Segmentation Masks**: Binary or multi-class segmentation labels
- **Directory Structure**: Organized training/validation splits

### Data Organization
```
data/
├── TrainVolumes/          # Training image volumes
├── TrainSegmentation/     # Training segmentation masks
├── TestVolumes/           # Testing image volumes
└── TestSegmentation/      # Testing segmentation masks
```

## Performance

The model typically achieves:
- **Dice Coefficient**: 0.85+ on liver segmentation tasks
- **Training Time**: ~2-4 hours on modern GPU hardware
- **Memory Usage**: ~8-12GB GPU memory during training
- **Inference Speed**: Real-time processing for single volumes

## Customization

### Adapting for Other Organs

To use this pipeline for other organ segmentation:

1. **Update Data Paths**: Modify data directory structure
2. **Adjust Output Channels**: Change based on number of classes
3. **Modify Transforms**: Adjust preprocessing for different organ characteristics
4. **Update Loss Functions**: Consider class imbalance and organ-specific challenges

### Hyperparameter Tuning

Key parameters to experiment with:
- **Learning Rate**: Try 1e-4 to 1e-6
- **Batch Size**: Increase if memory allows
- **Spatial Size**: Adjust based on organ size and available memory
- **Network Depth**: Modify number of levels and feature maps

## Troubleshooting

### Common Issues

- **Memory Errors**: Reduce spatial_size or batch_size
- **Poor Convergence**: Check learning rate and loss function
- **Data Loading Issues**: Verify NIfTI file integrity and paths
- **CUDA Errors**: Ensure PyTorch CUDA version compatibility

### Performance Tips

- **Data Caching**: Enable cache=True for faster training
- **Mixed Precision**: Consider using torch.cuda.amp for memory efficiency
- **Gradient Accumulation**: Implement for effective larger batch sizes
- **Early Stopping**: Monitor validation metrics to prevent overfitting

## Contributing

This project is open for contributions. Areas for improvement include:
- Additional data augmentation strategies
- Alternative network architectures
- Enhanced visualization tools
- Performance optimizations

## License

This project is licensed under the MIT License - see the LICENSE file for details.

