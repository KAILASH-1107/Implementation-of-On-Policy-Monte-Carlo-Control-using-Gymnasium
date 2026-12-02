# Implementation-of-On-Policy-Monte-Carlo-Control-using-Gymnasium
---

## Aim

To implement **Monte Carlo Control** using the Gymnasium `FrozenLake-v1` environment and learn an improved policy by estimating the action-value function from complete episodes.

---

## Problem Statement

The `FrozenLake-v1` environment consists of frozen tiles, holes, a start state, and a goal state. The agent must learn a policy that helps it reach the goal while avoiding holes.

The objective of this experiment is to:

1. Generate complete episodes using the Gymnasium environment.
2. Estimate the action-value function $Q(s,a)$ using Monte Carlo returns.
3. Use epsilon-greedy action selection for exploration and exploitation.
4. Improve the policy based on the learned Q-values.
5. Display the final Q-table, estimated state-value function, learned policy, and learning curve.

---

## Software Requirements

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description







## Theory

Monte Carlo methods learn from **complete episodes**. An episode is a sequence of states, actions, and rewards:

$$
S_0, A_0, R_1, S_1, A_1, R_2, \ldots, S_T
$$

The return from time step $t$ is:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
$$

Monte Carlo Control estimates the action-value function:

$$
Q(s,a)
$$

The incremental update rule is:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[G_t - Q(s,a)\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $s$ | Current state |
| $a$ | Action taken in state $s$ |
| $G_t$ | Return from time step $t$ |
| $Q(s,a)$ | Action-value estimate |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |

---

## Epsilon-Greedy Policy

Monte Carlo Control uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1 - \epsilon$, the agent exploits by selecting the action with the highest Q-value.

The greedy action is selected as:

$$
a = \arg\max_a Q(s,a)
$$

The final learned policy is:

$$
\pi(s) = \arg\max_a Q(s,a)
$$

---

## Algorithm



## Python Program

-------------------------------------------------
#### Monte Carlo Control


```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create Environment
# -------------------------------------------------
env = gym.make('FrozenLake-v1', is_slippery=False)
n_states = env.observation_space.n
n_actions = env.action_space.n

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
num_episodes = 20000
gamma = 0.99
alpha = 0.1
epsilon = 0.1
max_steps_per_episode = 100

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------
Q = np.zeros((n_states, n_actions))
episode_rewards = []

# -------------------------------------------------
# Epsilon-Greedy Action Selection with Tie-Breaking
# -------------------------------------------------
def epsilon_greedy_action(state, epsilon):
    if np.random.rand() < epsilon:
        return env.action_space.sample()
    else: 
        # Break ties randomly when Q-values are identical
        state_action_values = Q[state]
        max_value = np.max(state_action_values)
        # Find all actions that share the maximum value
        best_actions = np.flatnonzero(state_action_values == max_value)
        return np.random.choice(best_actions)

# -------------------------------------------------
# Generate One Complete Episode
# -------------------------------------------------
def generate_episode(epsilon):
    """
    Generates one episode using the current epsilon-greedy policy.
    Returns a list of (state, action, reward).
    """
    episode = []
    state, info = env.reset()

    for _ in range(max_steps_per_episode):
        action = epsilon_greedy_action(state, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        episode.append((state, action, reward))
        state = next_state

        if terminated or truncated:
            break

    return episode

# -------------------------------------------------
# Monte Carlo Control
# -------------------------------------------------
for episode_idx in range(num_episodes):
    # Generate an episode using the fixed epsilon policy
    episode = generate_episode(epsilon)

    # Calculate returns and update Q-table (Constant-alpha MC Control)
    G = 0
    # Track visited state-action pairs for first-visit MC
    visited = set()

    # Calculate episode reward sum for learning curve
    total_reward = sum([step[2] for step in episode])
    episode_rewards.append(total_reward)

    # Traverse the episode backward to accumulate return
    for t in reversed(range(len(episode))):
        state, action, reward = episode[t]
        G = reward + gamma * G

        if (state, action) not in visited:
            visited.add((state, action))
            # Update Q-table with constant-alpha
            Q[state, action] += alpha * (G - Q[state, action])

# -------------------------------------------------
# Extract Greedy Policy
# -------------------------------------------------
optimal_policy = np.argmax(Q, axis=1)
state_values = np.max(Q, axis=1)

# -------------------------------------------------
# Display Results
# -------------------------------------------------
def print_policy(policy):
    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }
    policy_grid = np.array([action_symbols[action] for action in policy]).reshape(4, 4)
    print("\nLearned Policy:")
    print(policy_grid)

def print_value_function(values):
    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))

print("Name:Kailash V")
print("Ref:212224240067")
print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)
print_policy(optimal_policy)

success_rate = np.mean(episode_rewards[-1000:])
print("\nAverage reward over last 1000 episodes:", success_rate)

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------
window = 500
moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)
print("Name:Kailash V")
print("Ref:212224240067")

plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Monte Carlo Control - Fixed Epsilon(0.1)")
plt.grid(True)
plt.show()

env.close()




```

---

## Output
<img width="542" height="580" alt="image" src="https://github.com/user-attachments/assets/a553cc8a-ede0-45c3-8a94-909a0a8fb4ba" />

<img width="821" height="560" alt="image" src="https://github.com/user-attachments/assets/2c84e17e-17a4-4c1c-b91a-fa3ea8d9946a" />





## Result

Thus, the On-Policy Monte Carlo Control algorithm was successfully implemented using the Gymnasium FrozenLake environment. The Q-table was updated using Monte Carlo returns, and the learned policy, state-value function and learning curve were obtained.




## Inference

The Monte Carlo Control algorithm learns an improved policy through repeated episodes. The Q-table estimates the action values, and the epsilon-greedy method balances exploration and exploitation. The learned policy helps the agent reach the goal while avoiding holes. The learning curve shows the improvement in the agent's performance during training.





---

