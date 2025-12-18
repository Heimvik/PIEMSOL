# PIEMSOL - Pulse-Induction ElectroMagnetic Simulator for Overground Litter

**NOTE: The entire README.md is AI-generated code.**

It should also be noted that the framework has been developed with assistance from the generative AI tool Github Copilot with either Claude Sonnet 4.5, Claude Opus 4.5 or Gemini 3 Pro.

PIEMSOL (Pulse-Induction ElectroMagnetic Simulator for Overground Litter) is a comprehensive machine learning framework for Time-Domain Electromagnetic (TDEM) pulse induction signal simulation, classification, and analysis. The system simulates electromagnetic decay curves from buried metallic targets and trains convolutional neural networks for binary classification (target present/absent).

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Framework Architecture](#framework-architecture)
- [Main Menu Options](#main-menu-options)
- [Dataset Operations](#dataset-operations)
- [Model Analysis Tools](#model-analysis-tools)
- [Classification Plots](#classification-plots)
- [Model Management](#model-management)
- [Configuration](#configuration)
- [File Structure](#file-structure)

## Installation

```bash
pip install -r requirements.txt
```

Required packages:
- simpeg >= 0.20.0
- discretize >= 0.10.0
- tensorflow >= 2.13.0
- keras >= 2.13.0
- numpy >= 1.24.0
- scipy >= 1.10.0
- h5py >= 3.8.0
- matplotlib >= 3.7.0
- scikit-learn

## Quick Start

Run the main simulator:

```bash
python piemsol_sim.py
```

The interactive menu system guides you through dataset generation, model training, and analysis.

## Framework Architecture

### Core Components

**piemsol_sim.py**
- Main entry point with interactive menu system
- Implements `PiemsolSimulator` for TDEM forward modeling
- Manages workflow orchestration between all components
- Provides `SystemStatus` class for real-time status tracking

**piemsol_classifier.py**
- `PiemsolClassifier` class: 1D CNN for binary classification
- Model building, training, validation, and testing
- Keras (.keras) and TFLite (.tflite) model support
- Quantization pipeline (FP32 to INT8)
- FLOP calculation and architecture analysis
- Multi-SNR performance evaluation

**piemsol_conditioner.py**
- `PiemsolConditioner` class: signal preprocessing
- Noise injection for SNR testing (late-time noise calculation)
- Log-scale transformation: log10(signal/1e-6) * 0.2
- Min-max normalization and 8-bit quantization
- Dataset conditioning pipeline

**piemsol_plotter.py**
- `PiemsolPlotter` class: dataset visualization
- `ClassifierPlotter` class: ML metrics visualization
- Training history plots (loss, accuracy, learning rate)
- Confusion matrices (standard and normalized)
- ROC curves (TPR vs FPR, Pd vs Pfa)
- Multi-SNR analysis plots
- Model architecture diagrams

**piemsol_logger.py**
- `PiemsolLogger` class: HDF5 data management
- Dataset initialization, storage, and loading
- Train/validation/test splitting
- File discovery and selection interface
- Metadata tracking

**piemsol_config.py**
- `PiemsolConfig` class: simulation configuration
- Loads parameters from config.json
- Transmitter/receiver geometry
- Target properties and conductivity models
- Mesh and time discretization settings

## Main Menu Options

### Option 1: Generate New Dataset (Unique Target Distances)

Creates datasets where loop height and target depth vary randomly within specified ranges.

**Inputs:**
- Number of target-present simulations
- Number of target-absent simulations

**Output:**
- HDF5 file in `Datasets/Simulation_N/` directory
- Filename format: `YYYYMMDD_HHMMSS_TPn_TAm.h5`

**Simulation Process:**
- Random loop height from loop_z_range
- Random target depth from target_z_range
- Target-absent cases: 50% probability of target in soil (below ground)
- Cylindrical mesh generation for TDEM forward modeling
- Stores: time channels, decay curves, labels, loop_z, target_z

### Option 2: Generate New Dataset (Equal Target Distance)

Creates datasets where target is always at a fixed distance below the loop.

**Inputs:**
- Number of simulations
- Target distance below loop (in cm)

**Output:**
- HDF5 file in `Datasets/Simulation_N_EqualDist/` directory
- Filename format: `YYYYMMDD_HHMMSS_Nn_Dd.ddm.h5`

**Key Feature:**
- Target presence determined by whether target center is above ground (z > 0)
- Useful for studying distance-specific responses

### Option 3: Generate New Dataset (Specific Placements)

Creates datasets with exact (coil_z, target_z) combinations specified by user.

**Input Format:**
```
(coil1,target1),(coil2,target2),...
Example: (0.6,0.1),(0.4,-0.1),(0.6,-)
```

**Interpretation:**
- `(0.6,0.1)`: coil at 0.6m, target at 0.1m (above ground - present)
- `(0.4,-0.1)`: coil at 0.4m, target at -0.1m (below ground - absent)
- `(0.6,-)`: coil at 0.6m, no target

**Output:**
- HDF5 file in `Datasets/Simulation_N_SpecificPlacements/` directory

### Option 4: Load Existing Dataset

Opens file browser to select HDF5 dataset from `Datasets/` directory.

**Display Information:**
- File path and size
- Last modified timestamp
- Number of files found

**Selection Methods:**
- Enter file number
- Type full path manually
- Type 'q' to cancel

## Dataset Operations

After loading a dataset, the Dataset Operations menu provides comprehensive tools:

### Option 1: Visualize Dataset

Interactive visualization of simulation data.

**Features:**
- Quick log-log plot of all decay curves
- Combined view with conductivity models
- Mesh visualization
- Target placement inspection

### Option 2: Print Dataset Statistics

Displays metadata:
- Total simulations
- Target present/absent counts
- Time samples
- Creation timestamp
- File path

### Option 3: Condition Dataset

Applies preprocessing pipeline for ML training.

**Conditioning Steps:**
1. Extract last 1024 time samples
2. Clip signal: [1e-10, 0.7]
3. Log-scale: 0.2 * log10(signal/1e-6)
4. Clip to [0, 3.3]
5. 8-bit quantization (uint16)

**Output:**
- New HDF5 file: `originalname_conditioned.h5`
- Option to switch to conditioned dataset for subsequent operations

### Option 4: Split Dataset

Divides dataset into training, validation, and test sets.

**Default Ratios:**
- Training: 70%
- Validation: 15%
- Testing: 15%

**Output Files:**
- `datasetname_train.h5`
- `datasetname_val.h5`
- `datasetname_test.h5`

**Splitting Strategy:**
- Stratified split (maintains class balance)
- Random shuffling before split
- Independent storage for each subset

### Option 5: Train Classifier

Builds and trains 1D CNN on training data.

**Model Architecture:**
- Input: (1024, 1) time-series
- Conv1D Block 1: 16 filters, kernel=7, MaxPool=4, Dropout=0.2
- Conv1D Block 2: 32 filters, kernel=5, MaxPool=4, Dropout=0.2
- Conv1D Block 3: 16 filters, kernel=3, MaxPool=4, Dropout=0.2
- Flatten
- Dense: 32 units, Dropout=0.4
- Output: 2 units (softmax)

**Training Parameters:**
- Default epochs: 20
- Default batch size: 32
- Optimizer: Adam (learning rate schedule with ReduceLROnPlateau)
- Loss: Sparse categorical crossentropy
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Inputs:**
- Number of epochs (default: 20)
- Batch size (default: 32)

**Display:**
- Training progress bar
- Epoch-by-epoch metrics
- Final training accuracy

### Option 6: Validate Classifier

Evaluates trained model on validation set.

**Metrics Displayed:**
- Validation loss
- Validation accuracy
- Per-sample inference time

**Requirement:**
- Model must be trained (Option 5) or loaded (Option 11)

### Option 7: Test Classifier

Evaluates model on held-out test set.

**Metrics Displayed:**
- Test loss
- Test accuracy
- Confusion matrix
- Classification report (precision, recall, F1-score)

**Requirement:**
- Model must be trained or loaded
- Test split must exist

### Option 8: Quantize Model

Converts Keras model to INT8 TFLite format for edge deployment.

**Process:**
1. Select representative dataset (typically test set)
2. Build TFLite converter
3. Apply INT8 quantization
4. Calibrate using representative data
5. Save quantized model

**Output:**
- TFLite file: `quantized_inN_pM_YYYYMMDD_HHMMSS.tflite`
- N: input length, M: parameter count

**Compression:**
- Typical 4x size reduction (FP32 to INT8)

### Option 9: Classification Plots

Comprehensive visualization menu with 10 plot types:

**Sub-option 1: Confusion Matrix**
- Raw counts of TP, TN, FP, FN
- Standard layout

**Sub-option 2: Normalized Confusion Matrix**
- Row-normalized (percentages per class)
- Better for imbalanced datasets

**Sub-option 3: ROC Curve (Standard)**
- True Positive Rate vs False Positive Rate
- Displays AUC score
- Diagonal reference line

**Sub-option 4: ROC Curve (Detection Theory)**
- Probability of Detection (Pd) vs Probability of False Alarm (Pfa)
- Optional SNR specification
- Military/radar convention

**Sub-option 5: Prediction Distribution**
- Histogram of prediction probabilities
- Separate distributions for each true class
- Shows model confidence

**Sub-option 6: Multi-SNR ROC Analysis**
- ROC curves at multiple SNR levels
- Compares performance under noise
- Inputs: SNR values (comma-separated in dB), late time for noise calculation
- Option to use quantized model

**Sub-option 7: Multi-SNR Confusion Matrix and Distribution**
- Grid of confusion matrices at different SNRs
- Prediction distributions for each SNR
- Shows degradation pattern

**Sub-option 8: Multi-SNR Accuracy Analysis**
- Accuracy vs SNR plot
- Both Keras and quantized models (if available)
- Identifies noise tolerance threshold

**Sub-option 9: Multi-SNR AUC Analysis**
- AUC vs SNR plot
- Tracks discriminative power under noise
- Compares FP32 and INT8 models

**Sub-option 10: All Classification Plots**
- Generates options 1-5 in sequence
- Comprehensive reporting

### Option 10: Model Analysis (FLOPs, Parameters, Architecture)

Advanced model profiling with 11 sub-options:

**Sub-option 1: Calculate FLOPs**
- Computes floating-point operations per inference
- Layer-by-layer breakdown
- Total MFLOPs and GFLOPs
- Option to save to text file

**Sub-option 2: Model Architecture Diagram**
- Generates PNG visualization
- Shows layer types, shapes, connections
- Output: `model_architecture.png`

**Sub-option 3: Full LaTeX Report**
- Comprehensive model documentation
- Architecture table, parameters, FLOPs
- Ready for academic papers
- Output: `model_report.tex`

**Sub-option 4: Layer-by-Layer Summary**
- TensorFlow model.summary() output
- Layer types, output shapes, parameter counts
- Console display

**Sub-option 5: Build Model (Without Training)**
- Creates untrained model architecture
- Input: desired input length
- Useful for architecture inspection

**Sub-option 6: Model Size Analysis**
- Keras model size (MB)
- Quantized model size (KB)
- Compression ratio
- Memory footprint comparison

**Sub-option 7: Profile Inference Time**
- Real-time latency measurement
- Inputs: batch size (default 1000), number of batches (default 10)
- Metrics: mean, std, min, max, median inference time
- Separate profiling for Keras and TFLite models
- Histogram visualization

**Sub-option 8: Compare Model Accuracy**
- Side-by-side accuracy comparison
- Keras FP32 vs TFLite INT8
- Identifies quantization accuracy loss
- Confusion matrix for both models

**Sub-option 9: Full Comprehensive Analysis**
- Runs all analysis tools (options 1-8)
- Inputs: number of inference runs (default 100)
- Generates complete model report
- Option to save results to JSON

**Sub-option 10: Multi-SNR Accuracy Comparison**
- Accuracy vs SNR for Keras and quantized models
- Dual-line plot showing degradation
- Requires both model types loaded
- Inputs: SNR values, late time

**Sub-option 11: Multi-SNR AUC Comparison**
- AUC vs SNR for both model types
- Shows discriminative power retention
- Comparison plot

### Option 11: Save/Load Model

Model persistence menu with 4 sub-options:

**Sub-option 1: Save Current Model**
- Saves Keras model to .keras format
- Default filename: `model_inN_pM_YYYYMMDD_HHMMSS.keras`
- User can specify custom name
- Stores in dataset directory

**Sub-option 2: Load Keras Model**
- Browse available .keras files in dataset directory
- Displays file size
- Option to enter path manually
- Loads model weights and architecture

**Sub-option 3: Load Quantized Model**
- Browse available .tflite files
- Displays file size in KB
- Initializes TFLite interpreter
- Enables quantized inference

**Sub-option 4: List Available Models**
- Shows all .keras files with sizes
- Shows all .tflite files with sizes
- Directory overview

## Model Management

### Model File Formats

**Keras Models (.keras)**
- Full precision (FP32)
- Includes optimizer state
- Can resume training
- Typical size: 200-300 KB

**TFLite Models (.tflite)**
- Quantized (INT8)
- Optimized for inference
- Cannot be trained
- Typical size: 50-80 KB

### Naming Conventions

- `model_in1024_p12818_20251218_120000.keras`: Keras model with 1024 inputs, 12818 parameters
- `quantized_in1024_p12818_20251218_120000.tflite`: Corresponding quantized model

## Configuration

Edit `config.json` to customize simulation parameters:

### Transmitter Configuration
- `tx_x`, `tx_y`, `tx_z`: Position coordinates (m)
- `tx_current`: Loop current (A)
- `tx_radius`: Loop radius (m)
- `tx_n_turns`: Number of turns

### Receiver Configuration
- `rx_x`, `rx_y`, `rx_z`: Position coordinates (m)
- `rx_radius`: Loop radius (m)
- `rx_n_turns`: Number of turns

### Target Configuration
- `target_radius`: Target outer radius (m)
- `target_height`: Target height (m)
- `target_thickness`: Wall thickness (m)
- `loop_z_range`: [min, max] loop heights (m)
- `target_z_range`: [min, max] target depths (m)

### Conductivity Models
- `air_conductivity`: Air conductivity (S/m)
- `soil_conductivity`: Soil conductivity (S/m)
- `aluminum_conductivity`: Metal target conductivity (S/m)

### Mesh Configuration
- `mesh_dh`: Base cell size (m)
- `mesh_dom_width`: Domain width (m)
- `separation_z`: Minimum z-separation between regions (m)

### Time Configuration
- `time_channel_start`: Start time (s)
- `time_channel_end`: End time (s)
- `time_channel_step`: Time step (s)
- `time_steps`: [[dt, n_steps], ...] for simulation
- `waveform_off_time`: Step-off time (s)
- `simulation_t0`: Simulation start time (s)

## File Structure

```
SIMPEG/
├── piemsol_sim.py           # Main entry point
├── piemsol_classifier.py    # CNN classifier
├── piemsol_conditioner.py   # Signal preprocessing
├── piemsol_plotter.py       # Visualization tools
├── piemsol_logger.py        # Data management
├── piemsol_config.py        # Configuration loader
├── config.json              # Simulation parameters
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── Datasets/               # Generated HDF5 datasets
│   ├── Simulation_N/
│   ├── Simulation_N_EqualDist/
│   └── Simulation_N_SpecificPlacements/
├── Models/                 # Trained models (optional)
└── Images/                 # Generated plots (optional)
    └── Plots/
```

## HDF5 Dataset Structure

Each dataset file contains:

```
dataset.h5
├── simulations/
│   ├── simulation_0/
│   │   ├── time (dataset)
│   │   ├── decay (dataset)
│   │   └── attributes: label, loop_z, target_z, target_present, target_type, target_conductivity
│   ├── simulation_1/
│   └── ...
└── metadata/
    └── attributes: num_simulations, num_target_present, num_target_absent, time_samples, creation_time
```

## Typical Workflow

1. Generate raw dataset (Option 1, 2, or 3)
2. Load dataset (Option 4)
3. Visualize and inspect (Dataset Operations Option 1)
4. Condition dataset (Dataset Operations Option 3)
5. Split into train/val/test (Dataset Operations Option 4)
6. Train classifier (Dataset Operations Option 5)
7. Validate performance (Dataset Operations Option 6)
8. Test on held-out set (Dataset Operations Option 7)
9. Generate classification plots (Dataset Operations Option 9)
10. Quantize for deployment (Dataset Operations Option 8)
11. Analyze and compare models (Dataset Operations Option 10)
12. Save trained models (Dataset Operations Option 11)

## Performance Considerations

**Simulation:**
- Each simulation takes 0.5-2 seconds depending on mesh resolution
- Large datasets (N > 1000) can take hours to generate
- Mesh is reused across simulations for efficiency

**Training:**
- 20 epochs typically takes 1-5 minutes on modern CPU
- GPU acceleration available through TensorFlow
- Batch size affects memory usage and convergence

**Inference:**
- Keras model: ~1-2 ms per sample (CPU)
- Quantized model: ~0.5-1 ms per sample (CPU)
- Batch inference significantly faster than sequential

## System Requirements

**Minimum:**
- Python 3.8+
- 8 GB RAM
- 2 GB free disk space

**Recommended:**
- Python 3.8-3.10
- 16 GB RAM
- GPU with CUDA support (optional)
- 10 GB free disk space

## License

See LICENSE file for details.
