# Step-by-Step Implementation Guide: Intra-Cluster Routing with PPO Actor-Critic (MATSP)

## Objective & Scope
Build a reinforcement learning system using **Proximal Policy Optimization (PPO)** with an **Actor-Critic** architecture to solve **intra-cluster routing** for a Multi-Agent Traveling Salesperson Problem (MATSP) with shared cities, given pre-computed TSP instances and cluster definitions.

- **Current Phase:** Intra-cluster routing (single-agent routing within a cluster; allocation of shared cities across clusters is deferred to a later phase).
- **Architecture Split:**
  - **Golang:** Environment state management, transition dynamics (`Step`), distance/reward calculation, rollout orchestration, and inference/training communication.
  - **Python (e.g., PyTorch):** Actor-Critic neural networks, action masking, rollout buffer storage, advantage estimation, and PPO clipped surrogate updates.

---

## Core Rule for the AI Agent: Discuss Before Finalizing
Before writing production code or locking in final interfaces, **present and discuss all implementation options, trade-offs, data contracts, and edge cases with the user**. Wait for confirmation at each phase gate before finalizing the architecture.

---

## Step 1: Discuss & Finalize System Architecture & Bridge
Before coding, discuss with the user how Go and Python will communicate during training and inference:
- **Option A — gRPC / Local IPC Service:** Go runs the environment simulation and streams states/rewards to a Python RL trainer/inference worker (or vice versa).
- **Option B — Python Environment Wrapper / Shared Memory or JSON/Protobuf over RPC:** Clean separation between Go graph/simulation logic and PyTorch autodiff.
- **Option C — ONNX Runtime in Go for Inference + Python Offline/Batch PPO Updates:** Export trained policies to ONNX for fast Go inference while keeping PPO updates in Python.

**Discussion Checklist:**
1. Latency per `Step` and batch rollout throughput.
2. How cluster subgraphs and distance matrices are serialized across the boundary.
3. Whether multi-agent parallel rollouts (Go goroutines) will be used immediately or after single-cluster PPO converges.

---

## Step 2: Design & Discuss the Go Environment (`State`, `Reset`, `Step`)
Discuss and finalize the Go structs and methods using the existing TSP instance and cluster assignments:

- **State Representation:**
  - `CurrentCity` (index within the active cluster)
  - `DistanceMatrix` (pairwise distances among cities in the cluster)
  - `VisitedMask` (fixed-length boolean/int mask tracking visited vs. unvisited cities in the cluster)
  - Optional normalized features (e.g., remaining unvisited count, step index).
- **Reward Design:**
  - Negative step distance (e.g., `-dist(current, nextCity)`) so maximizing cumulative return via PPO gradient ascent minimizes total tour distance.
  - Discuss terminal conditions (all cluster cities visited, optional return-to-depot/start leg if part of the tour definition, and invalid-action safeguards).
- **Complexity & Safety:**
  - Ensure `Step` is deterministic given inputs, handles boundary cases cleanly, and avoids mutating shared base TSP/cluster structures unexpectedly.

---

## Step 3: Design & Discuss the Actor-Critic Network & Action Masking
Discuss the neural network architecture and probability mechanics in Python before coding:

- **Actor Network:**
  - Takes the cluster state and outputs raw logits over candidate cities in the cluster.
  - Applies **Action Masking** prior to `Softmax` by setting logits of already-visited cities to a large negative number (e.g., `-1e9` rather than raw `-inf` to avoid `NaN` gradients) so invalid cities get zero probability.
  - Samples `nextCity` from the masked categorical distribution and records $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$.
- **Critic Network:**
  - Takes the state and estimates state value $V_\phi(s_t)$ (expected remaining return / negative distance).
  - Discuss whether the Actor and Critic share a trunk/encoder or use separate networks.

---

## Step 4: Implement & Discuss Rollout Collection and Advantage Estimation
Discuss how trajectories are collected and evaluated:

- **Rollout Buffer:** Store `(State, Action, Reward, ValueEstimate, OldLogProb, Done)` across episodes/steps in a cluster.
- **Advantage Calculation ($A_t$):**
  - Discuss one-step TD error $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ vs. Generalized Advantage Estimation (GAE).
  - Clarify discount factor $\gamma$ (e.g., $\gamma = 1.0$ or slightly below $1.0$) and advantage normalization during PPO epochs.

---

## Step 5: Implement & Discuss the PPO Clipped Objective Update
Discuss training hyperparameters and loss terms before finalizing the training loop:

- **Probability Ratio:**
  $$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp\left(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\right)$$
- **Clipped Surrogate Objective:**
  $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\hat{A}_t \right) \right]$$
  with clipping hyperparameter $\epsilon$ (commonly `0.2`).
- **Combined Loss:** Discuss actor clipped loss, critic value regression loss (e.g., MSE/Huber against target returns), optional entropy bonus for exploration, and number of update epochs/mini-batches per rollout.

---

## Step 6: Verification, Baselines & Handoff to Shared-City Allocation
Before moving to multi-cluster shared-city allocation:
1. Validate intra-cluster PPO learning curves (decreasing total tour distance over training iterations).
2. Compare RL route lengths against simple heuristics (e.g., nearest-neighbor) on sample clusters.
3. Document the finalized Go–Python interface so it can later extend to multi-agent coordination and shared-city assignment.