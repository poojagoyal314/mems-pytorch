# MEMS Fault Classification — PyTorch 1D-CNN

![CI Pipeline](https://github.com/poojagoyal314/mems-pytorch/actions/workflows/ci.yml/badge.svg)

A containerised 1D-CNN that classifies MEMS vibration sensor faults from raw time-series signals.

## Classes
- 0 — Normal operation
- 1 — Imbalance fault
- 2 — Bearing fault

## Architecture
- 3x Conv1d layers with ReLU + MaxPool1d
- Fully connected classifier with Dropout
- Input: [batch, 1, 1000] — 1 second at 1kHz
- Output: [batch, 3] class logits

## Run training in Docker
```bash
docker compose up
```

## Stack
- PyTorch 2.11 (CPU)
- Docker + docker-compose
- GitHub Actions CI
