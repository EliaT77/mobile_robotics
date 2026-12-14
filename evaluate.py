import os
os.environ["AUTO_UNWRAP_TRANSFORMED_ENV"] = "True"

import time
import argparse
import tempfile
import torch
import mujoco
import mujoco.viewer

from torchrl.envs.utils import step_mdp, set_exploration_type, ExplorationType
from benchmarl.algorithms import MappoConfig
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

# Import the 5-agent task config and builder from train_fixed.py
from train_fixed import QuadrupedTaskConfig, quadruped_env_builder

# GLFW Keycode Constants (Conflict-free in MuJoCo Passive Viewer)
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_DOWN = 264
KEY_UP = 265
KEY_PAGE_UP = 266
KEY_PAGE_DOWN = 267
KEY_HOME = 268
KEY_END = 269

# Punctuation & Numpad fallbacks (also free in MuJoCo)
KEY_COMMA = 44       # '<' Rotate Left
KEY_PERIOD = 46      # '>' Rotate Right
KEY_SLASH = 47       # '/' Height Down
KEY_SEMICOLON = 59   # ';' Height Up
KEY_KP_2 = 322
KEY_KP_4 = 324
KEY_KP_5 = 325
KEY_KP_6 = 326
KEY_KP_7 = 327
KEY_KP_8 = 328
KEY_KP_9 = 329
KEY_KP_SUBTRACT = 333
KEY_KP_ADD = 334


def main():
    parser = argparse.ArgumentParser(description="Interactive 5-Agent Quadruped Controller (Terrain-Aware)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the saved BenchMARL checkpoint (.pt)")
    parser.add_argument(
        "--xml",
        type=str,
        default="../mujoco_menagerie/anybotics_anymal_c/scene_eval_test.xml",
        help="Path to evaluation MuJoCo XML scene",
    )
    parser.add_argument("--random-spawn", action="store_true", help="Spawn at random XY locations on the terrain")
    parser.add_argument("--spawn-radius", type=float, default=14.0, help="Max XY spawn radius (m) if --random-spawn is set")
    parser.add_argument("--free-cam", action="store_true", help="Disable camera auto-follow")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("🧹 Initializing temporary folder for BenchMARL evaluation logs...")
    with tempfile.TemporaryDirectory() as temp_trash_folder:

        print("🧠 Rebuilding 5-Agent neural network architecture...")
        task = QuadrupedTaskConfig(
            n_agents=5,
            xml_path=args.xml,
            env_max_steps=50000,
            random_spawn=args.random_spawn,
            spawn_radius=args.spawn_radius,
        )

        # Must match the exact MLP architecture used during training
        model_config = MlpConfig.get_from_yaml()
        model_config.num_cells = [256, 256, 128]
        model_config.activation_class = torch.nn.ELU

        algorithm_config = MappoConfig.get_from_yaml()
        algorithm_config.share_param_critic = True

        experiment_config = ExperimentConfig.get_from_yaml()
        experiment_config.on_policy_n_envs_per_worker = 1
        experiment_config.on_policy_collected_frames_per_batch = 10
        experiment_config.on_policy_minibatch_size = 2
        experiment_config.train_device = device
        experiment_config.sampling_device = device
        experiment_config.buffer_device = device
        experiment_config.loggers = []
        experiment_config.save_folder = temp_trash_folder

        experiment = Experiment(
            task=task,
            algorithm_config=algorithm_config,
            model_config=model_config,
            critic_model_config=model_config,
            seed=42,
            config=experiment_config,
        )

        print(f"📂 Loading trained weights from: {args.checkpoint}")
        checkpoint_dict = torch.load(args.checkpoint, map_location=device, weights_only=False)

        try:
            experiment.losses["agents"].load_state_dict(checkpoint_dict["loss_agents"])
            print("✅ Brain weights loaded successfully!")
        except Exception as e:
            print(f"❌ Failed to load weights into the agents module: {e}")
            return

        policy = experiment.policy
        policy.eval()

        print(f"🌍 Starting evaluation environment: {args.xml}")
        env = quadruped_env_builder(
            xml_path=args.xml,
            num_envs=1,
            device=device,
            max_steps=50000,
            random_spawn=args.random_spawn,
            spawn_radius=args.spawn_radius,
        )
        base_env = env.base_env

        # Disable training sensor noise for clean interactive evaluation
        base_env.dr_enabled = False

        # Interactive target state: [v_x^ref, v_y^ref, w_z^ref, z_ref]
        cmd_state = {
            "vx": 0.6,
            "vy": 0.0,
            "wz": 0.0,
            "z": base_env.default_z_ref,
        }

        def apply_commands():
            base_env.commands[0, 0] = cmd_state["vx"]
            base_env.commands[0, 1] = cmd_state["vy"]
            base_env.commands[0, 2] = cmd_state["wz"]
            base_env.commands[0, 3] = cmd_state["z"]

        def key_callback(keycode):
            # Forward / Backward (vx) -> Up/Down Arrows or Numpad 8/2
            if keycode in (KEY_UP, KEY_KP_8):
                cmd_state["vx"] = min(3.0, cmd_state["vx"] + 0.15)
            elif keycode in (KEY_DOWN, KEY_KP_2):
                cmd_state["vx"] = max(-3.0, cmd_state["vx"] - 0.15)

            # Strafe Left / Right (vy) -> Left/Right Arrows or Numpad 4/6
            elif keycode in (KEY_LEFT, KEY_KP_4):
                cmd_state["vy"] = min(0.8, cmd_state["vy"] + 0.15)
            elif keycode in (KEY_RIGHT, KEY_KP_6):
                cmd_state["vy"] = max(-0.8, cmd_state["vy"] - 0.15)

            # Yaw Turn Left / Right (wz) -> ',' / '.' or Numpad 7/9
            elif keycode in (KEY_COMMA, KEY_KP_7):
                cmd_state["wz"] = min(1.2, cmd_state["wz"] + 0.2)
            elif keycode in (KEY_PERIOD, KEY_KP_9):
                cmd_state["wz"] = max(-1.2, cmd_state["wz"] - 0.2)

            # Height Up / Down (z_ref) -> PageUp/PageDown or ';' / '/' or Numpad +/-
            elif keycode in (KEY_PAGE_UP, KEY_SEMICOLON, KEY_KP_ADD):
                cmd_state["z"] = min(0.68, cmd_state["z"] + 0.02)
            elif keycode in (KEY_PAGE_DOWN, KEY_SLASH, KEY_KP_SUBTRACT):
                cmd_state["z"] = max(0.36, cmd_state["z"] - 0.02)

            # Stop Horizontal Movement -> Home / End / Numpad 5
            elif keycode in (KEY_HOME, KEY_END, KEY_KP_5):
                cmd_state["vx"] = 0.0
                cmd_state["vy"] = 0.0
                cmd_state["wz"] = 0.0

            apply_commands()

        td = env.reset()
        apply_commands()

        model = base_env.model
        data = base_env.datas[0]

        print("\n🎮 CONFLICT-FREE CONTROLS (Click inside the 3D MuJoCo window):")
        print("   [ UP / DOWN Arrows ]       : Increase / Decrease Forward Speed (vx)")
        print("   [ LEFT / RIGHT Arrows ]    : Strafe Left / Right Speed (vy)")
        print("   [ , (<) / . (>) Keys ]     : Rotate Left / Right Yaw (wz)")
        print("   [ PageUp / PageDown ]      : Increase / Decrease Height (or ';' and '/')")
        print("   [ Home / End / Numpad 5 ]  : Stop moving (Stand in place)\n")

        max_episodes = 10
        current_episode = 1

        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
            while viewer.is_running():
                step_start = time.time()

                apply_commands()

                with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                    td = policy(td)

                td = env.step(td)

                # Keep camera tracking the robot across the large terrain
                if not args.free_cam:
                    viewer.cam.lookat[:] = data.qpos[0:3]

                viewer.sync()

                x, y, z = data.qpos[0], data.qpos[1], data.qpos[2]
                z_rel = z - base_env._get_ground_height_np(x, y)
                print(
                    f"\r📍 Pos: ({x: .2f}, {y: .2f}, z:{z: .2f}m | h_rel:{z_rel: .2f}m) | "
                    f"🎯 Cmd -> vx:{cmd_state['vx']: .2f} vy:{cmd_state['vy']: .2f} "
                    f"wz:{cmd_state['wz']: .2f} z_ref:{cmd_state['z']: .2f}m   ",
                    end="",
                    flush=True,
                )

                is_done = td["next", "done"].any() or td["next", "truncated"].any()

                if is_done:
                    print(f"\n💥 Episode {current_episode} ended (fall or max steps reached).")
                    current_episode += 1

                    if current_episode > max_episodes:
                        print(f"🏁 Reached max episodes ({max_episodes}). Closing viewer...")
                        break

                    td = env.reset()
                    apply_commands()
                else:
                    td = step_mdp(td)

                time_until_next_step = model.opt.timestep * base_env.decimation - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)

    print("\n✨ Evaluation finished cleanly.")


if __name__ == "__main__":
    main()