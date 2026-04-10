# HiveEdge

HiveEdge is a decentralized multi-agent simulation for urban traffic mapping.
It compares a stigmergic ledger architecture against a centralized federated-learning-style baseline under transmission load.

## Features

- 20x20 urban congestion ground-truth grid (randomized with reproducible seed)
- 50 mobile agents (45 honest, 5 malicious)
- Stigmergic ledger with two-agent validation for coordinate finalization
- Agent economy model with tokens and reputation
- Centralized bottleneck model with exponential latency penalty
- Publication-ready matplotlib figure with 3 subplots:
  - Grid coverage over time
  - Processing latency comparison (HiveEdge vs centralized FL)
  - Agent economy scatter (tokens vs reputation)

## Repository Structure

- `hiveedge_sim.py`: Main executable simulation script
- `requirements.txt`: Python dependencies

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`

## Quick Start

1. Create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
python -m pip install -r requirements.txt
```

3. Run the simulation.

```powershell
python hiveedge_sim.py
```

## Expected Output

The script prints summary statistics in the terminal and displays a 1x3 figure showing system performance and agent economy outcomes.

## Notes

- The simulation uses a fixed RNG seed for reproducibility.
- In headless environments, set matplotlib backend to `Agg` before running if needed.

Example:

```powershell
$env:MPLBACKEND='Agg'
python hiveedge_sim.py
```
