"""Homework
    python -m homework3.main          # run from the reinforcement_learning/ folder
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from rl.core import Agent, Discrete, MultiDiscrete, Environment, StepResult
from rl.runner import Runner
from rl.utils import moving_average, set_global_seed

from homework3.cliff import CLIFF_GRID, make_grid


ACTIONS = [(0,1), (0,-1),  # up, down
           (1,0), (-1,0)]   # right, left

TRACK, CLIFF, START, FINISH = 0, 1, 2, 3
#environment
class CliffEnvironment(Environment):

    def __init__(self, grid, observation_space, max_steps, seed=None):
        self.observation_space = MultiDiscrete(observation_space)   # define spaces first...
        self.action_space = Discrete(len(ACTIONS))

        self.grid = grid
        goal_coords = np.argwhere(self.grid == FINISH)
        self.goal_y, self.goal_x = goal_coords[0]
        super().__init__(seed=seed, max_episode_steps=max_steps)  # ...then call super()

    def _reset(self):
        start_coords = np.argwhere(self.grid == START)
        self.y, self.x = start_coords[0]
        # return (self.x, self.y, abs(self.goal_x -self.x), abs(self.goal_y - self.y)), {}
        return (self.x, self.y), {}

    def _step(self, action):
        dx, dy = ACTIONS[action]

        new_x = self.x + dx
        new_y = self.y + dy

        if new_x<0 or new_x>=self.grid.shape[1] or new_y<0 or new_y>=self.grid.shape[0]: ##Getting offgrid
            reward = -1
            at_goal = False 
        elif self.grid[new_y,new_x] == CLIFF: ##Getting into the cliff
            start_coords = np.argwhere(self.grid == START)
            self.y, self.x = start_coords[0]
            reward = -100
            at_goal = False
        elif self.grid[new_y,new_x] == FINISH: ##Reached goal
            reward = -1
            self.x = new_x
            self.y = new_y
            at_goal = True
        else: ##Any of the movements inside the grid
            reward = -1
            self.x = new_x
            self.y = new_y
            at_goal = False
        # return StepResult(observation=(self.x, self.y, abs(self.goal_x-self.x), abs(self.goal_y - self.y)), reward=reward, terminated=at_goal)
        return StepResult(observation=(self.x, self.y), reward=reward, terminated=at_goal)


#agent

class Jumbo_Qlearning(Agent):
    def __init__(self, observation_space, action_space, gamma=1, epsilon=0.1, step_size_alpha=0.1, seed=None):
        super().__init__(observation_space, action_space, seed)
        self.q_state_action_value = np.zeros(tuple(self.observation_space.sizes)+(self.action_space.n,))
      
        self.epsilon = epsilon
        self.step_size_alpha = step_size_alpha
        self.gamma = gamma

    def act(self, obs):
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_space.n))
        
        best = np.flatnonzero(self.q_state_action_value[tuple(obs)] == self.q_state_action_value[tuple(obs)].max())
        return int(self.rng.choice(best))
    
    def update(self, t):
        if t.terminated == True:
            bootstrapped_value = 0
        else:
            bootstrapped_value = np.max(self.q_state_action_value[tuple(t.next_obs)])
        self.q_state_action_value[tuple(t.obs) + (t.action,)] = self.q_state_action_value[tuple(t.obs) + (t.action,)] + self.step_size_alpha * (t.reward + self.gamma*bootstrapped_value - self.q_state_action_value[tuple(t.obs) + (t.action,)])
        return {}

    def on_episode_start(self, observation) -> None:
        return

    def on_episode_end(self) -> None:
        return

class Jumbo_SARSA(Agent):
    def __init__(self, observation_space, action_space, gamma=1, epsilon=0.1, step_size_alpha=0.1, seed=None):
        super().__init__(observation_space, action_space, seed)
        self.q_state_action_value = np.zeros(tuple(self.observation_space.sizes)+(self.action_space.n,))
      
        self.epsilon = epsilon
        self.step_size_alpha = step_size_alpha
        self.gamma = gamma
        self.next_action = None

    def act(self, obs):
        if self.next_action is None:
            if self.training and self.rng.random() < self.epsilon:
                return int(self.rng.integers(self.action_space.n))
            best = np.flatnonzero(self.q_state_action_value[tuple(obs)] == self.q_state_action_value[tuple(obs)].max())
            return int(self.rng.choice(best))
        else:
            return self.next_action
    
    def update(self, t):
        if t.terminated == True:
            bootstrapped_value = 0
        else:
            if self.training and self.rng.random() < self.epsilon:
                self.next_action = int(self.rng.integers(self.action_space.n))
            else:
                best = np.flatnonzero(self.q_state_action_value[tuple(t.next_obs)] == self.q_state_action_value[tuple(t.next_obs)].max())
                self.next_action = int(self.rng.choice(best))
            bootstrapped_value = self.q_state_action_value[tuple(t.next_obs) + (self.next_action,)]
        self.q_state_action_value[tuple(t.obs) + (t.action,)] = self.q_state_action_value[tuple(t.obs) + (t.action,)] + self.step_size_alpha * (t.reward + self.gamma*bootstrapped_value - self.q_state_action_value[tuple(t.obs) + (t.action,)])
        return {}

    def on_episode_start(self, observation) -> None:
        self.next_action = None

    def on_episode_end(self) -> None:
        return


#experiment

NUM_RUNS = 50           # independent runs per method (seeds 0 .. NUM_RUNS-1), averaged in the plot
NUM_EPISODES = 500
NUM_STEPS = 1000        # per-episode step limit (the shortest path is 13 steps)
ALPHA = 0.1
EPSILON = 0.1
GAMMA = 1
WINDOW = 10             # moving-average window on top of the run average
AGENTS = {"Sarsa": Jumbo_SARSA, "Q-learning": Jumbo_Qlearning}
CELL_COLORS = {TRACK: "#f2f2f2", CLIFF: "#555555", START: "#9ecae1", FINISH: "#a1d99b"}


def make_env(seed):
    grid = make_grid(CLIFF_GRID)
    return CliffEnvironment(grid=grid, observation_space=(grid.shape[1], grid.shape[0]), max_steps=NUM_STEPS, seed=seed)


def train_once(agent_cls, seed):
    """One run: a fresh environment and agent with this seed. Returns per-episode returns and lengths,
    the number of episodes cut off by the step limit, and the trained agent."""
    set_global_seed(seed)
    env = make_env(seed)
    agent = agent_cls(env.observation_space, env.action_space, gamma=GAMMA, epsilon=EPSILON,
                      step_size_alpha=ALPHA, seed=seed)
    history = Runner(env, agent, callbacks=[]).train(num_episodes=NUM_EPISODES)
    returns = np.array([h.total_reward for h in history], dtype=float)
    lengths = np.array([h.length for h in history], dtype=float)
    truncated = sum(not h.terminated for h in history)
    return returns, lengths, truncated, agent


def greedy_path(agent, max_steps=100):
    """(x, y) cells visited by the greedy policy from the start."""
    env = make_env(seed=0)
    agent.eval()
    obs, _ = env.reset()
    agent.on_episode_start(obs)
    path = [obs]
    for _ in range(max_steps):
        result = env.step(agent.act(obs))
        obs = result.observation
        path.append(obs)
        if result.done:
            break
    agent.train()
    return path


def plot_learning_curves(curves):
    """Left: sum of rewards per episode (as in the book). Right: episode length."""
    fig, (ax_r, ax_l) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    episodes = np.arange(WINDOW, NUM_EPISODES + 1)
    for name, (returns, lengths) in curves.items():
        ax_r.plot(episodes, moving_average(returns.mean(axis=0), WINDOW), label=name)
        ax_l.plot(episodes, moving_average(lengths.mean(axis=0), WINDOW), label=name)
    ax_r.set_ylim(-100, 0)    # early episodes go far below -100; this keeps the interesting part readable
    ax_r.set_ylabel("Sum of rewards during episode")
    ax_l.set_ylim(0, 100)
    ax_l.set_ylabel("Episode length (steps)")
    for ax in (ax_r, ax_l):
        ax.set_xlabel("Episode")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Cliff walking: mean of {NUM_RUNS} runs, moving average over {WINDOW} episodes "
                 f"(α = {ALPHA}, ε = {EPSILON}, γ = {GAMMA})")


def plot_paths(paths):
    grid = make_grid(CLIFF_GRID)
    codes = sorted(CELL_COLORS)
    fig, ax = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
    ax.imshow(grid, origin="lower", cmap=ListedColormap([CELL_COLORS[c] for c in codes]),
              vmin=min(codes) - 0.5, vmax=max(codes) + 0.5)
    for (name, path), offset in zip(paths.items(), (0.12, -0.12)):     # small offset so overlapping paths stay visible
        xs = [p[0] for p in path]
        ys = [p[1] + offset for p in path]
        ax.plot(xs, ys, "-o", markersize=3, linewidth=2, label=f"{name}: {len(path) - 1} steps")
    ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)
    ax.set_title(f"Greedy path after {NUM_EPISODES} training episodes, run with seed 0 (dark = cliff)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)


def main():
    curves, paths = {}, {}
    for name, agent_cls in AGENTS.items():
        all_returns, all_lengths, total_truncated = [], [], 0
        for seed in range(NUM_RUNS):
            returns, lengths, truncated, agent = train_once(agent_cls, seed)
            all_returns.append(returns)
            all_lengths.append(lengths)
            total_truncated += truncated
            if seed == 0:
                paths[name] = greedy_path(agent)     # greedy path of the first run's agent
        curves[name] = (np.array(all_returns), np.array(all_lengths))
        last = curves[name][0][:, -100:].mean()
        print(f"{name}: mean return over the last 100 episodes = {last:.1f}, "
              f"truncated episodes = {total_truncated} of {NUM_RUNS * NUM_EPISODES}")
    plot_learning_curves(curves)
    plot_paths(paths)
    plt.show()


if __name__ == "__main__":
    main()