import os
os.environ["AUTO_UNWRAP_TRANSFORMED_ENV"] = "True"

import argparse
from dataclasses import dataclass
from functools import partial
from typing import Dict, List, Optional
import torch

from benchmarl.algorithms import MappoConfig
from benchmarl.environments.common import Task, TaskClass
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
from torchrl.data import Composite, CompositeSpec
from torchrl.envs.transforms import CatFrames, Compose, TransformedEnv

from scenario import QuadrupedCoordinatorMarlEnv

# Enable TensorFloat-32 (TF32) on RTX 4060 Ada Lovelace Tensor Cores
torch.backends.cudnn.benchmark = True
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")


def quadruped_env_builder(
    num_envs: int = 64,
    continuous_actions: bool = True,
    seed: Optional[int] = None,
    device: str = "cuda",
    max_steps: int = 1000,
    **kwargs,
):
    xml_path = kwargs.get("xml_path", "../mujoco_menagerie/anybotics_anymal_c/scene.xml")

    base_env = QuadrupedCoordinatorMarlEnv(
        xml_path=xml_path,
        num_envs=num_envs,
        seed=seed,
        device=device,
        max_steps=max_steps,
        random_spawn=kwargs.get("random_spawn", False),
        spawn_radius=kwargs.get("spawn_radius", 14.0),
    )

    # Stack the last 3 observation frames so the policy & critic can infer terrain/actuator dynamics
    env = TransformedEnv(
        base_env,
        Compose(
            CatFrames(
                N=3,
                dim=-1,
                in_keys=[("agents", "observation")],
                out_keys=[("agents", "observation")],
                reset_key="_reset",
            )
        ),
    )
    return env


@dataclass
class QuadrupedTaskConfig(TaskClass):
    n_agents: int = 5  # 4 Legs + 1 Coordinator
    xml_path: str = "../mujoco_menagerie/anybotics_anymal_c/scene.xml"
    env_max_steps: int = 1000
    random_spawn: bool = False
    spawn_radius: float = 14.0

    @property
    def config(self) -> dict:
        return {
            "n_agents": self.n_agents,
            "xml_path": self.xml_path,
            "max_steps": self.env_max_steps,
            "random_spawn": self.random_spawn,
            "spawn_radius": self.spawn_radius,
        }

    @staticmethod
    def associated_class():
        return QuadrupedTask

    @staticmethod
    def env_name() -> str:
        return "quadruped_5agent_marl"

    def get_env_fun(
        self,
        num_envs: int = 64,
        continuous_actions: bool = True,
        seed: Optional[int] = None,
        device: str = "cuda",
    ):
        return partial(
            quadruped_env_builder,
            num_envs=num_envs,
            continuous_actions=continuous_actions,
            seed=seed,
            device=device,
            xml_path=self.xml_path,
            max_steps=self.env_max_steps,
            random_spawn=self.random_spawn,
            spawn_radius=self.spawn_radius,
        )

    def supports_continuous_actions(self) -> bool:
        return True

    def supports_discrete_actions(self) -> bool:
        return False

    def has_render(self) -> bool:
        return False

    def max_steps(self, env=None) -> int:
        return self.env_max_steps

    @property
    def name(self) -> str:
        return "quadruped_5agent_marl"

    def action_spec(self, env) -> CompositeSpec:
        return env.unbatched_action_spec if hasattr(env, "unbatched_action_spec") else env.action_spec_unbatched

    def observation_spec(self, env) -> CompositeSpec:
        return env.unbatched_observation_spec if hasattr(env, "unbatched_observation_spec") else env.observation_spec_unbatched

    def reward_spec(self, env) -> Optional[CompositeSpec]:
        return env.unbatched_reward_spec if hasattr(env, "unbatched_reward_spec") else env.reward_spec_unbatched

    def done_spec(self, env) -> Optional[CompositeSpec]:
        return env.unbatched_done_spec if hasattr(env, "unbatched_done_spec") else env.done_spec_unbatched

    def state_spec(self, env) -> Optional[Composite]:
        return None

    def action_mask_spec(self, env) -> Optional[CompositeSpec]:
        return None

    def info_spec(self, env) -> Optional[CompositeSpec]:
        return getattr(env, "info_spec", None)

    def group_map(self, env) -> Dict[str, List[str]]:
        return {
            "agents": [
                "leg_FL",
                "leg_FR",
                "leg_HL",
                "leg_HR",
                "coordinator",
            ]
        }


class QuadrupedTask(Task):
    QUADRUPED_WALK = None

    @staticmethod
    def associated_class():
        return QuadrupedTaskConfig


class LinearLRDecayHook:
    """Smoothly decays learning rate from initial_lr to final_lr to prevent late-stage PPO collapse."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_updates: int,
        initial_lr: float,
        final_lr: float,
    ):
        self.optimizer = optimizer
        self.original_step = optimizer.step
        self.total_updates = max(1, total_updates)
        self.initial_lr = initial_lr
        self.final_lr = final_lr
        self.current_update = 0

    def __call__(self, *args, **kwargs):
        self.current_update += 1
        progress = min(1.0, self.current_update / self.total_updates)
        current_lr = self.initial_lr - progress * (self.initial_lr - self.final_lr)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = current_lr
        return self.original_step(*args, **kwargs)


def inject_lr_scheduler(
    experiment: Experiment,
    batch_size: int,
    epochs: int,
    minibatch_size: int,
    max_frames: int,
    initial_lr: float = 3e-4,
    final_lr: float = 1e-5,
):
    total_rollouts = max_frames // batch_size
    batches_per_rollout = batch_size // minibatch_size
    total_updates = total_rollouts * epochs * batches_per_rollout

    optimizers = getattr(experiment, "optimizers", None)
    if optimizers and isinstance(optimizers, dict):
        for _, opt in optimizers.items():
            if isinstance(opt, torch.optim.Optimizer):
                opt.step = LinearLRDecayHook(opt, total_updates, initial_lr, final_lr)

    print(
        f"[LR SCHEDULER] Injected linear LR decay: {initial_lr:.1e} -> {final_lr:.1e} "
        f"across {total_updates} gradient updates."
    )


def main():
    parser = argparse.ArgumentParser(description="5-Agent Quadruped MARL Training (RTX 4060 Optimized)")
    parser.add_argument(
        "--xml",
        type=str,
        default="../mujoco_menagerie/anybotics_anymal_c/scene.xml",
        help="Path to MuJoCo XML scene",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional path to a saved checkpoint (.pt) to fine-tune from",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=10_000_000,
        help="Total environment frames to collect",
    )
    parser.add_argument(
        "--random-spawn",
        action="store_true",
        help="Scatter parallel envs across the terrain",
    )
    parser.add_argument(
        "--spawn-radius",
        type=float,
        default=14.0,
        help="Max XY spawn radius (m)",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running 5-Agent Quadruped MARL on {device.upper()} (RTX 4060 Stabilized)")

    task = QuadrupedTaskConfig(
        n_agents=5,
        xml_path=args.xml,
        random_spawn=args.random_spawn,
        spawn_radius=args.spawn_radius,
    )

    # Actor & Critic Network Architecture: 3-layer MLP [256, 256, 128]
    model_config = MlpConfig.get_from_yaml()
    model_config.num_cells = [256, 256, 128]
    model_config.activation_class = torch.nn.ELU

    # MAPPO Configuration (stabilized for 5 simultaneous continuous agents)
    algorithm_config = MappoConfig.get_from_yaml()
    algorithm_config.share_param_critic = True
    algorithm_config.clip_epsilon = 0.15   # Tightened from 0.2 to prevent 5-agent joint policy overshoot
    algorithm_config.entropy_coef = 0.001  # Lowered from 0.005 so late-stage gait stays crisp
    algorithm_config.lmbda = 0.95

    experiment_config = ExperimentConfig.get_from_yaml()
    experiment_config.gamma = 0.99  # Discount factor lives in ExperimentConfig
    experiment_config.train_device = device
    experiment_config.sampling_device = device
    experiment_config.buffer_device = device
    experiment_config.num_collection_workers = 0

    # RTX 4060 (8GB VRAM) Optimal Batching:
    # 64 parallel envs * 512 rollout steps = 32,768 frames per rollout batch (~1.4 GB VRAM)
    tot_envs = 64
    rollout_steps = 512
    batch_size = tot_envs * rollout_steps  # 32,768 frames

    experiment_config.on_policy_n_envs_per_worker = tot_envs
    experiment_config.on_policy_collected_frames_per_batch = batch_size
    experiment_config.on_policy_epochs = 5             # 5 epochs (40 updates/rollout) prevents late collapse
    experiment_config.on_policy_minibatch_size = 4096  # 8 fast GPU minibatches per epoch

    initial_lr = 1e-4 if args.resume else 3e-4
    final_lr = 1e-5

    experiment_config.lr = initial_lr
    experiment_config.clip_grad_norm = True
    experiment_config.clip_grad_val = 0.5              # Tightened from 1.0 to block critic/contact spikes
    experiment_config.evaluation = False
    experiment_config.render = False
    experiment_config.loggers = []

    experiment_config.max_n_frames = args.max_frames
    experiment_config.checkpoint_interval = batch_size * 10  # Save checkpoint every 327,680 frames
    experiment_config.checkpoint_at_end = True
    experiment_config.save_folder = "checkpoints_quadruped_5agents"

    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=model_config,
        seed=42,
        config=experiment_config,
    )

    # Optional: Load weights from a high-performing mid-training checkpoint (.pt)
    if args.resume:
        print(f"[RESUME] Loading weights from checkpoint: {args.resume}")
        checkpoint_dict = torch.load(args.resume, map_location=device, weights_only=False)
        experiment.losses["agents"].load_state_dict(checkpoint_dict["loss_agents"])
        print("[RESUME] Weights loaded successfully! Fine-tuning with conservative LR...")

    inject_lr_scheduler(
        experiment=experiment,
        batch_size=batch_size,
        epochs=experiment_config.on_policy_epochs,
        minibatch_size=experiment_config.on_policy_minibatch_size,
        max_frames=experiment_config.max_n_frames,
        initial_lr=initial_lr,
        final_lr=final_lr,
    )

    print("\n[START] Starting stabilized training...\n")
    try:
        experiment.run()
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Training stopped by user.")


if __name__ == "__main__":
    main()
