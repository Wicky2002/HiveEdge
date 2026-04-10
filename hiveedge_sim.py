"""
HiveEdge: Decentralized multi-agent urban traffic mapping simulation.

This script simulates:
1. A decentralized stigmergic ledger where agents validate each other's data.
2. A centralized baseline with congestion-induced latency penalties.
3. Agent-level token and reputation dynamics under honest vs malicious behavior.

Requirements: numpy, matplotlib
Run: python hiveedge_sim.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# Global simulation parameters
# ----------------------------
GRID_SIZE = 20
NUM_AGENTS = 50
NUM_MALICIOUS = 5
TIME_STEPS = 150

INITIAL_REPUTATION = 50.0
INITIAL_TOKENS = 0.0

REWARD_TOKENS = 6.0
REWARD_REPUTATION = 2.5
PENALTY_REPUTATION = 7.5
PENALTY_TOKENS = 0.5

# Matching tolerance for floating-point submissions
MATCH_TOLERANCE = 1e-6

# Latency model (ms)
DECENTRALIZED_LATENCY_MS = 4.0  # O(1)-like local/peer transaction cost
CENTRAL_BASE_LATENCY_MS = 8.0
CENTRAL_THRESHOLD = 10
CENTRAL_EXP_GROWTH = 0.18
CENTRAL_SCALE_MS = 3.0

# Malicious sensing perturbation
MALICIOUS_OFFSET_RANGE = 0.35

# Reproducibility
RNG_SEED = 42


@dataclass
class Submission:
    """A single agent submission for one coordinate and one timestep."""

    agent_id: int
    value: float
    timestamp: int


class StigmergicLedger:
    """
    Global decentralized state.

    Maintains:
    - bounties: unmapped coordinates still seeking verified data
    - verified_data: finalized coordinate -> value
    - pending_submissions: first submission awaiting matching second submission

    Validation rule:
    Data for a coordinate is finalized only when a *different* agent submits
    a matching value for the same coordinate.
    """

    def __init__(self, grid_size: int, match_tolerance: float = 1e-6) -> None:
        self.grid_size = grid_size
        self.match_tolerance = match_tolerance

        self.bounties: Dict[Tuple[int, int], bool] = {
            (x, y): True for x in range(grid_size) for y in range(grid_size)
        }
        self.verified_data: Dict[Tuple[int, int], float] = {}
        self.pending_submissions: Dict[Tuple[int, int], Submission] = {}

    def submit(
        self,
        agent: "Agent",
        coord: Tuple[int, int],
        proposed_value: float,
        timestamp: int,
        agents: List["Agent"],
    ) -> None:
        """Handle a single submission and apply validation/economic rules."""
        if coord in self.verified_data:
            return

        new_submission = Submission(agent_id=agent.agent_id, value=proposed_value, timestamp=timestamp)

        # First submission for this coordinate: hold it as pending.
        if coord not in self.pending_submissions:
            self.pending_submissions[coord] = new_submission
            return

        existing = self.pending_submissions[coord]

        # Same agent cannot self-verify its own submission.
        if existing.agent_id == new_submission.agent_id:
            return

        # Validate if values match within tolerance.
        if np.isclose(existing.value, new_submission.value, atol=self.match_tolerance, rtol=0.0):
            self.verified_data[coord] = float((existing.value + new_submission.value) / 2.0)
            self.bounties.pop(coord, None)
            self.pending_submissions.pop(coord, None)

            # Reward both participating agents.
            agents[existing.agent_id].apply_reward(REWARD_TOKENS, REWARD_REPUTATION)
            agents[new_submission.agent_id].apply_reward(REWARD_TOKENS, REWARD_REPUTATION)
        else:
            # Mismatch indicates conflict; penalize both lightly and keep the newer value pending.
            agents[existing.agent_id].apply_penalty(PENALTY_TOKENS, PENALTY_REPUTATION)
            agents[new_submission.agent_id].apply_penalty(PENALTY_TOKENS, PENALTY_REPUTATION)
            self.pending_submissions[coord] = new_submission

    def coverage_percent(self) -> float:
        """Return percentage of grid cells with verified data."""
        total_cells = self.grid_size * self.grid_size
        return 100.0 * len(self.verified_data) / total_cells


class Agent:
    """Mobile sensing node with economy and behavior profile."""

    def __init__(self, agent_id: int, grid_size: int, rng: np.random.Generator, is_malicious: bool = False) -> None:
        self.agent_id = agent_id
        self.grid_size = grid_size
        self.rng = rng

        self.x = int(rng.integers(0, grid_size))
        self.y = int(rng.integers(0, grid_size))

        self.reputation = INITIAL_REPUTATION
        self.tokens = INITIAL_TOKENS
        self.is_malicious = is_malicious

    def move(self) -> None:
        """Move one unit in a random cardinal direction, clipped to grid boundaries."""
        direction = int(self.rng.integers(0, 4))
        if direction == 0:  # up
            self.x -= 1
        elif direction == 1:  # down
            self.x += 1
        elif direction == 2:  # left
            self.y -= 1
        else:  # right
            self.y += 1

        self.x = int(np.clip(self.x, 0, self.grid_size - 1))
        self.y = int(np.clip(self.y, 0, self.grid_size - 1))

    def sense(self, city_grid: np.ndarray) -> float:
        """Read local traffic value; malicious agents perturb it intentionally."""
        true_value = float(city_grid[self.x, self.y])
        if not self.is_malicious:
            return true_value

        offset = float(self.rng.uniform(-MALICIOUS_OFFSET_RANGE, MALICIOUS_OFFSET_RANGE))
        tampered = np.clip(true_value + offset, 0.0, 1.0)
        return float(tampered)

    def current_coord(self) -> Tuple[int, int]:
        return self.x, self.y

    def apply_reward(self, token_gain: float, reputation_gain: float) -> None:
        self.tokens += token_gain
        self.reputation = min(100.0, self.reputation + reputation_gain)

    def apply_penalty(self, token_loss: float, reputation_loss: float) -> None:
        self.tokens = max(0.0, self.tokens - token_loss)
        self.reputation = max(0.0, self.reputation - reputation_loss)


def centralized_latency_ms(active_transmissions: int) -> float:
    """
    Centralized baseline latency with congestion effects.

    If active transmissions <= threshold, latency remains near baseline.
    Above threshold, latency grows exponentially.
    """
    if active_transmissions <= CENTRAL_THRESHOLD:
        return CENTRAL_BASE_LATENCY_MS

    overflow = active_transmissions - CENTRAL_THRESHOLD
    penalty = CENTRAL_SCALE_MS * (np.exp(CENTRAL_EXP_GROWTH * overflow) - 1.0)
    return float(CENTRAL_BASE_LATENCY_MS + penalty)


def build_agents(grid_size: int, num_agents: int, num_malicious: int, rng: np.random.Generator) -> List[Agent]:
    """Initialize agents with a fixed malicious subset."""
    malicious_ids = set(rng.choice(num_agents, size=num_malicious, replace=False).tolist())
    return [
        Agent(agent_id=i, grid_size=grid_size, rng=rng, is_malicious=(i in malicious_ids))
        for i in range(num_agents)
    ]


def split_agent_metrics(agents: List[Agent]) -> Dict[str, np.ndarray]:
    """Convenience extractor for plotting final economy outcomes."""
    honest_tokens = [a.tokens for a in agents if not a.is_malicious]
    honest_rep = [a.reputation for a in agents if not a.is_malicious]

    malicious_tokens = [a.tokens for a in agents if a.is_malicious]
    malicious_rep = [a.reputation for a in agents if a.is_malicious]

    return {
        "honest_tokens": np.array(honest_tokens, dtype=float),
        "honest_rep": np.array(honest_rep, dtype=float),
        "mal_tokens": np.array(malicious_tokens, dtype=float),
        "mal_rep": np.array(malicious_rep, dtype=float),
    }


def run_simulation() -> None:
    rng = np.random.default_rng(RNG_SEED)

    # Ground-truth congestion map.
    city_grid = rng.uniform(0.0, 1.0, size=(GRID_SIZE, GRID_SIZE))

    # Decentralized ledger and agents.
    ledger = StigmergicLedger(grid_size=GRID_SIZE, match_tolerance=MATCH_TOLERANCE)
    agents = build_agents(GRID_SIZE, NUM_AGENTS, NUM_MALICIOUS, rng)

    # Histories tracked at each timestep.
    coverage_history: List[float] = []
    decentralized_latency_history: List[float] = []
    centralized_latency_history: List[float] = []

    mean_honest_tokens_history: List[float] = []
    mean_malicious_tokens_history: List[float] = []
    mean_honest_rep_history: List[float] = []
    mean_malicious_rep_history: List[float] = []

    active_transmissions_history: List[int] = []

    for t in range(TIME_STEPS):
        # In this model, all agents attempt transmission each step.
        active_transmissions = len(agents)
        active_transmissions_history.append(active_transmissions)

        for agent in agents:
            agent.move()
            sensed_value = agent.sense(city_grid)
            ledger.submit(
                agent=agent,
                coord=agent.current_coord(),
                proposed_value=sensed_value,
                timestamp=t,
                agents=agents,
            )

        # Track system metrics.
        coverage_history.append(ledger.coverage_percent())

        decentralized_latency_history.append(DECENTRALIZED_LATENCY_MS)
        centralized_latency_history.append(centralized_latency_ms(active_transmissions))

        honest_agents = [a for a in agents if not a.is_malicious]
        malicious_agents = [a for a in agents if a.is_malicious]

        mean_honest_tokens_history.append(float(np.mean([a.tokens for a in honest_agents])))
        mean_malicious_tokens_history.append(float(np.mean([a.tokens for a in malicious_agents])))
        mean_honest_rep_history.append(float(np.mean([a.reputation for a in honest_agents])))
        mean_malicious_rep_history.append(float(np.mean([a.reputation for a in malicious_agents])))

    # Prepare latency curve over transmission counts for publication-quality comparison.
    tx_range = np.arange(1, NUM_AGENTS + 1)
    centralized_curve = np.array([centralized_latency_ms(int(tx)) for tx in tx_range], dtype=float)
    decentralized_curve = np.full_like(centralized_curve, DECENTRALIZED_LATENCY_MS, dtype=float)

    # Final agent economy split.
    economy = split_agent_metrics(agents)

    # ----------------------------
    # Publication-style plotting
    # ----------------------------
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.family": "serif",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), constrained_layout=False)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.14, top=0.87, wspace=0.34)

    # Plot 1: Coverage over time.
    axes[0].plot(np.arange(TIME_STEPS), coverage_history, color="#1f77b4", lw=2.2)
    axes[0].set_title("Grid Coverage % over Time", pad=8)
    axes[0].set_xlabel("Timesteps")
    axes[0].set_ylabel("Coverage %")
    axes[0].set_ylim(0, 100)

    # Plot 2: Latency comparison by active transmissions.
    axes[1].plot(tx_range, centralized_curve, color="#d62728", lw=2.2, label="Centralized FL")
    axes[1].plot(tx_range, decentralized_curve, color="#2ca02c", lw=2.2, linestyle="--", label="HiveEdge")

    # Highlight operating point (all agents transmitting each timestep).
    live_tx = int(np.median(active_transmissions_history))
    live_central = centralized_latency_ms(live_tx)
    axes[1].scatter([live_tx], [live_central], color="#d62728", s=55, zorder=5)
    axes[1].annotate(
        f"Observed load: {live_tx} tx",
        xy=(live_tx, live_central),
        xytext=(-88, -28),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "0.7", "alpha": 0.9},
    )

    axes[1].set_title("Processing Latency: HiveEdge vs Centralized FL", pad=8)
    axes[1].set_xlabel("Number of Active Transmissions")
    axes[1].set_ylabel("Simulated Latency (ms, log scale)")
    axes[1].set_yscale("log")
    axes[1].legend(loc="upper left", frameon=True)

    # Plot 3: Agent economy scatter.
    axes[2].scatter(
        economy["honest_tokens"],
        economy["honest_rep"],
        color="#1f77b4",
        alpha=0.82,
        s=45,
        label="Honest Agents",
    )
    axes[2].scatter(
        economy["mal_tokens"],
        economy["mal_rep"],
        color="#d62728",
        alpha=0.9,
        marker="x",
        s=70,
        linewidths=2.0,
        label="Malicious Agents",
    )

    axes[2].set_title("Agent Economy: Tokens vs Reputation", pad=8)
    axes[2].set_xlabel("Tokens")
    axes[2].set_ylabel("Reputation")
    axes[2].set_xlim(left=0)
    axes[2].set_ylim(0, 105)
    axes[2].legend(loc="lower right", frameon=True)

    # Helpful summary in terminal for reproducibility checks.
    final_coverage = coverage_history[-1]
    print(f"Final verified coverage: {final_coverage:.2f}%")
    print(
        "Final mean reputation (honest vs malicious): "
        f"{mean_honest_rep_history[-1]:.2f} vs {mean_malicious_rep_history[-1]:.2f}"
    )
    print(
        "Final mean tokens (honest vs malicious): "
        f"{mean_honest_tokens_history[-1]:.2f} vs {mean_malicious_tokens_history[-1]:.2f}"
    )

    plt.show()


if __name__ == "__main__":
    run_simulation()
