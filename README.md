# EMG-IMU Based Human-Robot Interaction Recognition

## Project Overview

This project investigates human action and command recognition using wearable EMG and IMU signals from the MAGIC-HRI dataset.

Two deep learning architectures are evaluated:

- 1D Convolutional Neural Network (1D-CNN)
- CNN-BiLSTM

The objective is to evaluate cross-subject recognition performance, particularly on participants not used during model training.

## Dataset Information

- Dataset: MAGIC-HRI V01
- Participants: 11
- Sensor: Myo armband
- EMG channels: 8
- IMU channels: 10
- Total channels: 18
- Sampling frequency: 50 Hz
- Number of classes: 53
- Total trials: 5,830

**Important:** The dataset is not included in this repository. Users must obtain it from its original source and follow its access and licensing conditions.

## Methodology

The processing pipeline consists of:

1. Data acquisition
2. Data inspection and cleaning
3. Signal transformation
4. Subject-independent data splitting
5. Signal normalization
6. Window generation
7. Deep learning model training
8. Model evaluation and analysis

Each input window contains 150 samples and 18 channels, corresponding to a 3-second signal window.

## Deep Learning Models

### 1. 1D-CNN

The 1D-CNN model uses four Conv1D blocks followed by global average pooling and a 53-class softmax output layer.

### 2. CNN-BiLSTM

The CNN-BiLSTM model uses two Conv1D blocks followed by a bidirectional LSTM layer and a 53-class softmax output layer.

## Evaluation Strategy

The primary evaluation protocol is Leave-One-Subject-Out (LOSO) cross-validation.

Each participant is used once as an unseen test participant.

The evaluation metrics include:

- Trial-level accuracy
- Balanced accuracy
- Macro-F1 score
- Confusion matrix
- Statistical significance testing

## Main Results

The best-performing configuration was CNN-BiLSTM with whole-recording subject-wise normalization.

| Configuration | Accuracy | Macro-F1 |
|---|---:|---:|
| CNN-BiLSTM without subject-wise normalization | 30.1% | 25.1% |
| CNN-BiLSTM with whole-recording normalization | 34.3% | 30.0% |

**Note:** Whole-recording subject-wise normalization uses the complete unseen participant recording. It is transductive and should not be interpreted as a directly deployable online calibration method.

## Repository Contents

The repository contains the files and resources currently provided for this project.

Add the actual paths of the following research components when they are uploaded:

- Data preprocessing scripts
- Signal transformation and windowing scripts
- 1D-CNN training and evaluation scripts
- CNN-BiLSTM training and evaluation scripts
- LOSO cross-validation scripts
- Statistical analysis scripts
- Model weights and configuration files

## Installation

Create a Python environment and install the dependencies listed in the project's requirements file.

```bash
python -m venv venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

**Note:** Create `requirements.txt` with the actual package versions used in the experiments before using this command.

## Running the Project

Add the exact commands used to:

1. Prepare the dataset.
2. Run preprocessing.
3. Train the models.
4. Execute LOSO evaluation.
5. Generate result tables and figures.

The commands must match the actual scripts uploaded to this repository.

## Demo

A live demonstration of the deployable CNN-BiLSTM model is available here:

https://magic-h-vnnhqfrqxhgp5akajgv3uy.streamlit.app/

## Reproducibility

The research experiments use fixed random seeds and a subject-independent evaluation strategy.

To reproduce the reported results, users need the original dataset, the corresponding preprocessing configuration, model scripts, and evaluation scripts.

## Limitations

The study evaluates recognition of 53 fine-grained HRI classes across unseen participants. The achieved macro-F1 indicates that reliable autonomous exact-action recognition has not yet been established.

The model should therefore be considered a research prototype rather than a safety-critical autonomous robot controller.



