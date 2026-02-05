# THEMIS
This repository contains the research artifacts accompanying the paper
“THEMIS: Detecting Malicious Inference Execution on Edge AI Accelerators using EM Side-Channels.”

The goal of this repository is to enable reviewers and researchers to inspect, evaluate, and reproduce the methodology and experimental results presented in the paper, using either independently collected EM traces or compatible datasets.

## Contents
```text
.
├── Edge TPU/             # Script for running inference on the Edge TPU on the Coral Dev Board Mini
├── adversarial/          # Script used for generating adversarial examples with foolbox
├── model/                # VAE model, training, and evaluation script
├── preprocessing/        # Trace extraction, STFT, filterbank construction
├── models/               # Encoder and decoder architectures
├── trace_collection/     # Script for collecting EM traces
└── README.md
