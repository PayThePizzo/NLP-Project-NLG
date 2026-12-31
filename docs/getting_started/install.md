# Installation

## Requirements

The Poetry project declares Python `^3.12` (Python 3.12 or newer, below 4.0).
The experiment uses PyTorch and Transformers; installing `requirements.txt`
installs the pinned project environment.

## Install with pip

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Verify the installation

```bash
python run.py --help
python evaluate.py --help
python -m unittest test_project -v
```

The offline tests do not download model weights. A full or quick experiment
does download the configured models on first use and needs enough disk space
for their cache and enough device memory to load them in float32.
