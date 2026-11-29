# HiveEdge

HiveEdge is a decentralized multi-agent simulation for crowd-sourced urban traffic mapping. Mobile agents
report congestion readings into a **stigmergic ledger**: a reading only becomes part of the map once a second,
independent agent confirms it. Agents earn tokens and reputation for confirmed readings, so dishonest agents
are priced out of the system. The simulation compares this against a centralized, federated-learning-style
baseline in which every report goes through one server.

## Results

One run with the fixed seed (`python hiveedge_sim.py`):

| | |
|---|---|
| Verified map coverage after 150 steps | **98.5%** of the 20×20 grid |
| Mean reputation, honest vs malicious agents | 65.6 vs 0.0 |
| Mean tokens, honest vs malicious agents | 103.4 vs 0.0 |

Malicious readings rarely match an independent second reading, so they keep getting penalized instead of
finalized: the five malicious agents ended with no tokens and no reputation while honest agents prospered.

![Coverage over time, modelled latency, and the agent economy](docs/hiveedge_results.png)

The middle panel is an analytic model, not a measurement: centralized latency grows exponentially once more
than 10 transmissions compete for the server, while HiveEdge validation is local and stays flat. The model's
parameters are set in `hiveedge_sim.py`.

## What is simulated

- A 20×20 urban congestion ground-truth grid, randomized from a fixed seed
- 50 mobile agents: 45 honest, 5 malicious (reporting false congestion values)
- A stigmergic ledger with two-agent validation before a grid cell is finalized
- An agent economy: both agents earn tokens and reputation when their readings of a cell agree, and both
  lose some when they conflict
- A centralized bottleneck baseline with an exponential latency penalty under load

## Running it

Requirements: Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python hiveedge_sim.py
```

The script prints the summary statistics above and opens the three-panel figure. On a machine without a
display, set `MPLBACKEND=Agg` (PowerShell: `$env:MPLBACKEND='Agg'`).

## Repository structure

- `hiveedge_sim.py`: the whole simulation and figure
- `docs/hiveedge_results.png`: the figure from the run above
- `requirements.txt`: `numpy`, `matplotlib`

## Author

Dinuka Wickramasinghe ([@Wicky2002](https://github.com/Wicky2002))
