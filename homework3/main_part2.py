"""Part 2: MC vs TD on the windy staircase.

Compares the on-policy first-visit Monte Carlo agent from homework 2 (Jumbo) with Sarsa from Part 1
(Jumbo_SARSA) on the HW2 windy staircase racetrack. Both use the same environment, epsilon, gamma,
episodes, step limit and seeds. Shows the learning curves (episode length), the rewards per episode
and the greedy routes of each method. Nothing is saved; save figures from the plot window.

    python -m homework3.main_part2          # run from the reinforcement_learning/ folder
"""
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from homework2.main import FINISH, OFF_TRACK, START, TRACK, Jumbo
from homework2.racetracks import TRACK_3, make_grid
from homework2.windy import WindyRaceTrack, staircase_wind
from homework3.main_part1 import Jumbo_SARSA
from rl.runner import Runner
from rl.utils import moving_average, set_global_seed

WIND_PROB = 0.5
NUM_RUNS = 5            # independent runs per method (seeds 0 .. NUM_RUNS-1), averaged in the plots
NUM_EPISODES = 5000
NUM_STEPS = 2000        # per-episode step limit
EPSILON = 0.1
GAMMA = 1
ALPHA = 0.1             # Sarsa step size (MC uses the sample average 1/N, as in homework 2)
WINDOW = 100            # moving-average window on top of the run average
N_ROUTES = 3            # greedy routes drawn per method
TRACK_COLORS = {TRACK: "#f2f2f2", OFF_TRACK: "#555555", START: "#9ecae1", FINISH: "#a1d99b"}

# method name -> function building the agent for an environment and a seed
AGENTS = {
    "Monte Carlo (HW2)": lambda env, seed: Jumbo(env.observation_space, env.action_space,
                                                 epsilon=EPSILON, gamma=GAMMA, seed=seed),
    "Sarsa": lambda env, seed: Jumbo_SARSA(env.observation_space, env.action_space, gamma=GAMMA,
                                           epsilon=EPSILON, step_size_alpha=ALPHA, seed=seed),
}


def make_env(seed, max_steps=NUM_STEPS):
    grid = make_grid(TRACK_3)
    return WindyRaceTrack(grid=grid, grid_size=grid.shape[1], observation_space=(grid.shape[1], grid.shape[0], 5, 5),
                          max_episodes=max_steps, epsilon_vel_noise=0.1, seed=seed,
                          wind_x=staircase_wind(grid), wind_prob=WIND_PROB)


def train_once(name, seed):
    """One run of one method. Returns per-episode lengths and returns, truncated count, the trained agent."""
    set_global_seed(seed)
    env = make_env(seed)
    agent = AGENTS[name](env, seed)
    history = Runner(env, agent, callbacks=[]).train(NUM_EPISODES)
    lengths = np.array([h.length for h in history], dtype=float)
    returns = np.array([h.total_reward for h in history], dtype=float)
    truncated = sum(not h.terminated for h in history)
    return lengths, returns, truncated, agent


def greedy_route(env, agent):
    """One greedy episode from the start line: x and y lists (NaN gaps at restarts), steps, finished."""
    agent.eval()
    obs, _ = env.reset()
    agent.on_episode_start(obs)          # clears Sarsa's stored next action
    xs, ys = [obs[0]], [obs[1]]
    steps = 0
    while True:
        result = env.step(agent.act(obs))
        obs = result.observation
        steps += 1
        if (obs[2] == 0 and obs[3] == 0 and env.grid[obs[1], obs[0]] == START
                and not np.isnan(xs[-1]) and env.grid[ys[-1], xs[-1]] != START):
            xs.append(np.nan)
            ys.append(np.nan)
        xs.append(obs[0])
        ys.append(obs[1])
        if result.done:
            agent.train()
            return xs, ys, steps, result.terminated


def draw_track(ax, grid, wind):
    codes = sorted(TRACK_COLORS)
    ax.imshow(grid, origin="lower", cmap=ListedColormap([TRACK_COLORS[c] for c in codes]),
              vmin=min(codes) - 0.5, vmax=max(codes) + 0.5)
    wy, wx = np.nonzero(wind)
    ax.scatter(wx, wy, marker=r"$\rightarrow$", s=45, color="#7a9cc6", alpha=0.6)
    n_rows, n_cols = grid.shape
    ax.set_xticks(range(0, n_cols, 5))
    ax.set_yticks(range(0, n_rows, 5))
    ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)


def plot_curve(results, index, ylabel, title, ylim=None):
    """index 0 = episode lengths, 1 = sum of rewards; mean over runs, then a moving average."""
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    episodes = np.arange(WINDOW, NUM_EPISODES + 1)
    for name, res in results.items():
        mean = res[index].mean(axis=0)
        ax.plot(episodes, moving_average(mean, WINDOW), label=name)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\nmean of {NUM_RUNS} runs, moving average over {WINDOW} episodes\n"
                 f"wind_prob = {WIND_PROB}, ε = {EPSILON}, γ = {GAMMA}, Sarsa α = {ALPHA}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_routes(results):
    grid = make_grid(TRACK_3)
    wind = staircase_wind(grid)
    fig, axes = plt.subplots(1, len(results), figsize=(5.4 * len(results), 7.2), constrained_layout=True)
    for ax, (name, res) in zip(axes, results.items()):
        draw_track(ax, grid, wind)
        for i, (xs, ys, steps, finished) in enumerate(res[3]):
            ax.plot(xs, ys, "-o", color=f"C{i}", markersize=3, linewidth=1.6, alpha=0.85,
                    label=f"route {i + 1}: {steps} steps" + ("" if finished else " (not finished)"))
        ax.set_title(name)
        # legend below the panel so it never covers the track
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=8, frameon=False)
    fig.suptitle(f"Greedy routes after {NUM_EPISODES} episodes, run with seed 0\n"
                 f"wind → pushes right with probability {WIND_PROB}; velocity noise on", fontsize=11)


def main():
    results = {}
    for name in AGENTS:
        all_lengths, all_returns, total_truncated = [], [], 0
        routes = None
        start = time.time()
        for seed in range(NUM_RUNS):
            lengths, returns, truncated, agent = train_once(name, seed)
            all_lengths.append(lengths)
            all_returns.append(returns)
            total_truncated += truncated
            if seed == 0:                     # greedy routes of the first run's agent
                route_env = make_env(seed=100, max_steps=300)
                routes = [greedy_route(route_env, agent) for _ in range(N_ROUTES)]
            print(f"{name}: run {seed + 1}/{NUM_RUNS} done ({time.time() - start:.0f} s)")
        lengths, returns = np.array(all_lengths), np.array(all_returns)
        results[name] = (lengths, returns, total_truncated, routes)
        print(f"{name}: mean length over the last 500 episodes = {lengths[:, -500:].mean():.1f}, "
              f"truncated episodes = {total_truncated} of {NUM_RUNS * NUM_EPISODES}\n")
    plot_curve(results, 0, "Episode length (steps)", "MC vs Sarsa on the windy staircase: learning curves",
               ylim=(0, 300))
    plot_curve(results, 1, "Sum of rewards during episode", "MC vs Sarsa on the windy staircase: rewards",
               ylim=(-300, 0))
    plot_routes(results)
    plt.show()


if __name__ == "__main__":
    main()