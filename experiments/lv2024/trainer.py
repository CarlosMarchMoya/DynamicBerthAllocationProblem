import os
import random
import argparse
from collections import deque

import numpy as np
import torch


class Trainer:
    """
    DQN training loop for the Lv et al. agent.

    Interaction model
    -----------------
    * `instance_gen`  — generator that yields ONE BAPInstance per call.
    * `env`           — interactive BAP RL environment; must expose:
                            env.reset(instance) → state  (torch.Tensor [state_dim])
                            env.step(action)    → (next_state, reward, done, info)
                        where `action` ∈ {0, …, 4} is the selected heuristic index.

    Training flow (one epoch = one instance)
    -----------------------------------------
    1. Draw ONE instance from `instance_gen`.
    2. Run ONE full episode (collect every (s, a, r, s', done) into the replay buffer).
    3. If the buffer has reached `min_memory`, sample a mini-batch and call
       `agent.update()` (which internally handles ε-decay and hard target updates).
    4. Log and checkpoint at the configured intervals.

    Warm-up
    -------
    Before learning starts the loop fills the replay buffer with `min_memory`
    transitions using random actions.
    """

    def __init__(
        self,
        instance_gen,
        env,
        agent,
        num_epochs: int,
        save_every: int = 500,
        batch_size: int = 64,
        memory_size: int = 1024,
        min_memory: int = 50,
        checkpoint_dir: str = "checkpoints_lv",
        seed: int = 42,
        tag: str = "run",
    ):
        """
        Args:
            instance_gen:   Generator that yields ONE BAPInstance per next() call.
            env:            Interactive BAP RL environment (LvBAPEnvironment).
            agent:          LvAgent instance.
            num_epochs:     Total epochs (= total instances) to train on.
            save_every:     Save a checkpoint every this many epochs.
            batch_size:     Mini-batch size for each gradient step.
            memory_size:    Maximum replay buffer capacity.
            min_memory:     Minimum transitions in buffer before learning starts.
            checkpoint_dir: Directory for checkpoint files.
            seed:           Master random seed for Python random, NumPy, and PyTorch.
            tag:            Identifier embedded in checkpoint filenames (e.g. "80v5b").
        """
        self.instance_gen   = instance_gen
        self.env            = env
        self.agent          = agent
        self.num_epochs     = num_epochs
        self.save_every     = save_every
        self.batch_size     = batch_size
        self.memory         = deque(maxlen=memory_size)
        self.min_memory     = min_memory
        self.checkpoint_dir = checkpoint_dir
        self.seed           = seed
        self.tag            = tag

    # ------------------------------------------------------------------
    # Episode collection
    # ------------------------------------------------------------------

    def _collect_episode(self, instance, deterministic: bool = False) -> float:
        """
        Run one full episode on `instance`.
        When not deterministic, every transition is appended to the replay buffer.

        Returns:
            Total undiscounted episode reward.
        """
        state        = self.env.reset(instance)
        done         = False
        total_reward = 0.0

        while not done:
            action                      = self.agent.select_action(state, deterministic=deterministic)
            next_state, reward, done, _ = self.env.step(action)
            if not deterministic:
                self.memory.append((state, action, reward, next_state, float(done)))
            state        = next_state
            total_reward += reward

        return total_reward

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # --- Seed all random sources for reproducibility ---------------
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)

        episode_rewards = []   # rolling window for logging

        # --- Warm-up: fill replay buffer with random transitions ------
        print(f"[Trainer] Warming up replay buffer "
              f"(target: {self.min_memory} transitions)...")
        while len(self.memory) < self.min_memory:
            instance = next(self.instance_gen)
            self._collect_episode(instance, deterministic=False)

        print(f"[Trainer] Warm-up done ({len(self.memory)} transitions). "
              f"Starting training for {self.num_epochs} epochs...\n")

        # --- Main loop: one epoch = one new instance ------------------
        for epoch in range(1, self.num_epochs + 1):
            instance = next(self.instance_gen)

            # 1. Collect one episode (fills replay buffer)
            ep_reward = self._collect_episode(instance, deterministic=False)
            episode_rewards.append(ep_reward)

            # 2. One gradient update (only when buffer is ready)
            if len(self.memory) >= self.batch_size:
                batch = random.sample(self.memory, self.batch_size)
                loss  = self.agent.update(batch)
            else:
                loss = float('nan')

            window          = episode_rewards[-100:]
            mean_reward_100 = sum(window) / len(window)

            print(
                f"Epoch {epoch:5d}/{self.num_epochs} | "
                f"Loss: {loss:.4f} | "
                f"Ep.Reward: {ep_reward:.4f} | "
                f"Mean-100: {mean_reward_100:.4f} | "
                f"ε: {self.agent.epsilon:.4f}"
            )

            # 3. Checkpoint
            if epoch % self.save_every == 0:
                path = os.path.join(self.checkpoint_dir, f"ckpt_{epoch:05d}_{self.tag}.pt")
                self.agent.save_model(path)
                print(f"  → Checkpoint saved: {path}")

        # Final checkpoint
        path = os.path.join(self.checkpoint_dir, f"ckpt_final_{self.tag}.pt")
        self.agent.save_model(path)
        print(f"\n[Trainer] Training complete. Final model: {path}")


# ---------------------------------------------------------------------------
# Entry point: python trainer.py [args]
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from model import QNetwork, ACTION_NUMBER
    from agent import LvAgent
    from environment import LvBAPEnvironment

    parser = argparse.ArgumentParser(description="Train the Lv et al. DQN agent")
    parser.add_argument("--num-epochs",         type=int,   default=2000)
    parser.add_argument("--save-every",         type=int,   default=1000)
    parser.add_argument("--batch-size",         type=int,   default=64)
    parser.add_argument("--memory-size",        type=int,   default=1024)
    parser.add_argument("--min-memory",         type=int,   default=64)
    parser.add_argument("--checkpoint-dir",     type=str,   default="checkpoints_lv")
    parser.add_argument("--seed",               type=int,   default=42)
    parser.add_argument("--lr",                 type=float, default=1e-5)
    parser.add_argument("--gamma",              type=float, default=0.99)
    parser.add_argument("--epsilon-start",      type=float, default=0.99)
    parser.add_argument("--epsilon-end",        type=float, default=0.01)
    parser.add_argument("--epsilon-decay",      type=float, default=0.995)
    parser.add_argument("--target-update-freq", type=int,   default=20)
    parser.add_argument("--hidden-dims",        type=int,   nargs="+", default=[512, 256, 128])
    parser.add_argument("--num-berths",         type=int,   required=True,
                        help="Fixed number of berths; this alone determines the state/input "
                             "dimension, so a single model generalizes across vessel counts")
    parser.add_argument("--vessel-sizes",       type=int,   nargs="+", default=[80, 100, 120],
                        help="Vessel counts to cycle through during training (default matches "
                             "this repo's test-set vessel counts)")
    parser.add_argument("--congestion-levels",  type=float, nargs="+", default=[0.5, 1, 2],
                        help="Congestion factors C to cycle through during training")
    parser.add_argument("--normalization",      type=str,   default="wtsp",
                        choices=["wtsp", "fcfs", "spt", "priority", "lower_bound", "none"],
                        help="Denominator used to scale the per-step reward (see "
                             "LvBAPEnvironment docstring)")
    parser.add_argument("--device",             type=str,   default="cpu")
    parser.add_argument("--resume",             type=str,   default=None,
                        help="Path to a checkpoint to resume training from")
    args = parser.parse_args()

    # --- Build environment + instance generator -----------------------
    env = LvBAPEnvironment(
        num_berths=args.num_berths,
        vessel_sizes=tuple(args.vessel_sizes),
        congestion_levels=tuple(args.congestion_levels),
        seed=args.seed,
        normalization=args.normalization,
    )
    gen = env.instance_generator(seed=args.seed)   # must yield one instance per next()

    # --- Build model + agent ------------------------------------------
    # state_dim is derived from num_berths by the environment.
    model     = QNetwork(
        input_dim   = env.state_dim,
        output_dim  = ACTION_NUMBER,
        hidden_dims = tuple(args.hidden_dims),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    agent     = LvAgent(
        model               = model,
        optimizer           = optimizer,
        device              = args.device,
        gamma               = args.gamma,
        epsilon_start       = args.epsilon_start,
        epsilon_end         = args.epsilon_end,
        epsilon_decay       = args.epsilon_decay,
        target_update_freq  = args.target_update_freq,
    )

    if args.resume:
        agent.load_model(args.resume)
        print(f"[main] Resumed from {args.resume}")

    # --- Run training -------------------------------------------------
    trainer = Trainer(
        instance_gen   = gen,
        env            = env,
        agent          = agent,
        num_epochs     = args.num_epochs,
        save_every     = args.save_every,
        batch_size     = args.batch_size,
        memory_size    = args.memory_size,
        min_memory     = args.min_memory,
        checkpoint_dir = args.checkpoint_dir,
        seed           = args.seed,
        tag            = f"berths{args.num_berths}_{args.normalization}_seed{args.seed}",
    )
    trainer.train()
