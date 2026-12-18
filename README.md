# Protein Secondary Structure Prediction Using Deep Learning

## Overview
This project explores deep learning approaches for predicting protein secondary structures from amino acid sequences.

The framework investigates sequence representation and neural network architectures for classifying protein residues into three structural categories: alpha helix (H), beta strand (E) and coil (C).

## Objectives
- Encode amino acid sequences into numerical representations.
- Develop deep learning architectures for residue-level prediction.
- Explore CNN-based feature extraction.
- Implement bidirectional LSTM networks to capture sequence dependencies.
- Investigate attention-based sequence modelling.
- Evaluate prediction performance using Q3 accuracy.

## Methodology

Two model implementations were explored:

### Model 1: CNN-BiLSTM
- 1D convolutional layer for local sequence feature extraction.
- Two-layer bidirectional LSTM for sequential dependencies.
- Fully connected classification layer.

### Model 2: Embedding-BiLSTM-Attention
- Amino acid embedding representation.
- Bidirectional LSTM for contextual sequence learning.
- Attention mechanism for sequence feature weighting.
- Fully connected layer for three-class prediction.

## Dataset
CB513 protein dataset (for the CNN-BiLSTM implementation).

## Evaluation
The reported experimental result shows:

- Overall Q3 accuracy: 70.2%
- Helix accuracy: 72.4%
- Strand accuracy: 67.1%
- Coil accuracy: 71.3%

## Tools and Technologies
Python, PyTorch, NumPy, Pandas, CNN, BiLSTM and Attention Mechanisms.

## Applications
Computational biology, bioinformatics, protein structure analysis and scientific machine learning.
