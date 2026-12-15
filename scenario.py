import concurrent.futures
import mujoco
import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import Bounded, Categorical, Composite, UnboundedContinuous
from torchrl.envs import EnvBase


class QuadrupedCoordinatorMarlEnv(EnvBase):
    """
    5-Agent MARL Quadruped Environment based on Sarrocco & Bertelli (2025)
    with local 2.5D Height-Scan perception (5x3 grid) for stairs and uneven terrain.
    - Agents 0..3: Control the 3 joints of each respective leg (FL, FR, HL, HR).
    - Agent 4 (Coordinator): Outputs gait/posture modulation signals (torso height offset
      & front/hind leg amplitude scaling) and participates in centralized MAPPO critic value estimation.
    """

    def __init__(
        self,
        xml_path: str = "../mujoco_menagerie/anybotics_anymal_c/scene_train_stairs.xml",
        num_envs: int = 64,
        max_steps: int = 1000,
        seed: int = 42,
        device: str = "cuda",
        random_spawn: bool = False,
        spawn_radius: float = 14.0,
    ):
        super().__init__(device=device, batch_size=[num_envs])

        self.num_envs = num_envs
        self.n_agents = 5   # 4 Leg Agents + 1 Coordinator Agent
        self.n_actions = 3  # 3D action per agent
        self.random_spawn = random_spawn
        self.spawn_radius = spawn_radius

        # Local 2.5D Height-Scan grid in body frame: 5 longitudinal x 3 lateral = 15 points
        xs = torch.tensor([-0.40, -0.10, 0.20, 0.50, 0.80], dtype=torch.float32, device=self.device)
        ys = torch.tensor([-0.30, 0.00, 0.30], dtype=torch.float32, device=self.device)
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
        self.scan_pts_local = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # (15, 2)
        self.n_scan_pts = self.scan_pts_local.shape[0]  # 15

        # R^48 base obs + 3 prev coord actions + 15 height-scan + 5 one-hot agent ID = 71
        self.base_obs_dim = 48
        self.obs_dim = self.base_obs_dim + 3 + self.n_scan_pts + self.n_agents  # 71

        # Simulation timing (2ms physics step * 10 decimation = 50Hz control policy)
        self.decimation = 10
        self.max_steps = max_steps
        self.action_scale = 0.40  # Slightly wider residual range for stepping onto stairs

        # Termination thresholds
        self.roll_th = 0.85   # ~48 degrees max roll
        self.pitch_th = 0.85  # ~48 degrees max pitch
        self.z_min = 0.30     # Minimum healthy torso altitude above ground (meters)

        # Load single MuJoCo model (shared read-only across threads) & per-env MjData
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        for i in range(self.model.ngeom):
            if self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                self.model.geom_type[i] = mujoco.mjtGeom.mjGEOM_CAPSULE

        # Locate front-left and front-right foot geoms/bodies for obstacle clearance reward
        self._front_foot_source, self._front_foot_ids = self._resolve_front_foot_ids()

        # Cache heightfield metadata for O(1) terrain elevation lookups
        self.has_hfield = self.model.nhfield > 0
        if self.has_hfield:
            self._hf_nrow = int(self.model.hfield_nrow[0])
            self._hf_ncol = int(self.model.hfield_ncol[0])
            self._hf_size = self.model.hfield_size[0]  # [rx, ry, z_scale, base_z]
            self._hf_data = self.model.hfield_data[: self._hf_nrow * self._hf_ncol].reshape(
                self._hf_nrow, self._hf_ncol
            )
            self._hf_data_torch = torch.from_numpy(self._hf_data.astype(np.float32)).to(self.device)

        self.datas = [mujoco.MjData(self.model) for _ in range(self.num_envs)]
        for d in self.datas:
            mujoco.mj_forward(self.model, d)

        # Homing configuration
        if self.model.nkey > 0:
            self.qpos_init = self.model.key_qpos[0].copy()
            self.qvel_init = self.model.key_qvel[0].copy() if len(self.model.key_qvel) > 0 else np.zeros(self.model.nv)
        else:
            self.qpos_init = self.datas[0].qpos.copy()
            self.qvel_init = np.zeros(self.model.nv)

        self.q_homing_np = self.qpos_init[7:19].copy()
        self.q_homing = torch.tensor(self.q_homing_np, dtype=torch.float32, device=self.device)
        self.default_z_ref = float(self.qpos_init[2])

        # Pre-allocated CPU NumPy buffers for zero-copy fast C-thread stepping
        self._qpos_buf = np.zeros((self.num_envs, self.model.nq), dtype=np.float32)
        self._qvel_buf = np.zeros((self.num_envs, self.model.nv), dtype=np.float32)
        self._ctrl_buf = np.zeros((self.num_envs, 12), dtype=np.float32)
        self._front_feet_pos_buf = np.zeros((self.num_envs, 2, 3), dtype=np.float32)

        # GPU State & Command Tensors: [v_x^ref, v_y^ref, w_z^ref, z_ref]
        self.commands = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.commands[:, 0] = 0.8
        self.commands[:, 3] = self.default_z_ref

        self.prev_actions = torch.zeros((self.num_envs, self.n_agents, self.n_actions), dtype=torch.float32, device=self.device)
        self.step_counts = torch.zeros((self.num_envs, 1), dtype=torch.long, device=self.device)
        self.agent_ids = torch.eye(self.n_agents, dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.num_envs, -1, -1)

        # Domain Randomization bounds
        self.dr_enabled = True
        self.noise_pos_range = 0.05
        self.noise_vel_range = 0.05

        self._make_specs()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=min(self.num_envs, 16))

        if seed is not None:
            self._set_seed(seed)

    def _resolve_front_foot_ids(self) -> tuple[str, list[int]]:
        """Resolves MuJoCo IDs for the Front-Left (LF/FL) and Front-Right (RF/FR) feet."""
        candidate_pairs = [
            ("LF_FOOT", "RF_FOOT"),
            ("FL_FOOT", "FR_FOOT"),
            ("LF_foot", "RF_foot"),
            ("LF_SHANK", "RF_SHANK"),
        ]
        for obj_type, attr_name in [
            (mujoco.mjtObj.mjOBJ_SITE, "site_xpos"),
            (mujoco.mjtObj.mjOBJ_GEOM, "geom_xpos"),
            (mujoco.mjtObj.mjOBJ_BODY, "xpos"),
        ]:
            for left_name, right_name in candidate_pairs:
                lid = mujoco.mj_name2id(self.model, obj_type, left_name)
                rid = mujoco.mj_name2id(self.model, obj_type, right_name)
                if lid != -1 and rid != -1:
                    return attr_name, [lid, rid]
        raise ValueError("Could not find front foot geoms/sites/bodies (e.g. LF_FOOT, RF_FOOT) in MuJoCo XML.")

    def _get_ground_height_np(self, x: float, y: float) -> float:
        """Returns terrain height z_ground(x, y) in meters (0.0 on flat plane scenes)."""
        if not self.has_hfield:
            return 0.0
        rx, ry, z_scale, _ = self._hf_size
        col = int(np.clip((x + rx) / (2.0 * rx) * (self._hf_ncol - 1), 0, self._hf_ncol - 1))
        row = int(np.clip((y + ry) / (2.0 * ry) * (self._hf_nrow - 1), 0, self._hf_nrow - 1))
        return float(self._hf_data[row, col] * z_scale)

    def _get_ground_height_torch(self, xy: torch.Tensor) -> torch.Tensor:
        """Fully GPU-vectorized terrain height lookup for arbitrary (..., 2) XY coordinates."""
        if not self.has_hfield:
            return torch.zeros(xy.shape[:-1], device=self.device, dtype=torch.float32)
        rx, ry, z_scale, _ = self._hf_size
        cols = ((xy[..., 0] + rx) / (2.0 * rx) * (self._hf_ncol - 1)).long().clamp(0, self._hf_ncol - 1)
        rows = ((xy[..., 1] + ry) / (2.0 * ry) * (self._hf_nrow - 1)).long().clamp(0, self._hf_nrow - 1)
        return self._hf_data_torch[rows, cols] * float(z_scale)

    def _get_height_scan(self, base_xy: torch.Tensor, yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Samples the 5x3 local height-scan grid rotated by the robot's yaw.
        Returns:
            scan_rel: (B, 15) terrain height relative to ground under torso, clipped to [-0.5, 0.5] m
            z_ground_center: (B,) ground elevation directly underneath torso
        """
        z_ground_center = self._get_ground_height_torch(base_xy)  # (B,)
        if not self.has_hfield:
            return torch.zeros((self.num_envs, self.n_scan_pts), device=self.device, dtype=torch.float32), z_ground_center

        cos_y = torch.cos(yaw).unsqueeze(-1)  # (B, 1)
        sin_y = torch.sin(yaw).unsqueeze(-1)  # (B, 1)

        lx = self.scan_pts_local[:, 0].unsqueeze(0)  # (1, 15)
        ly = self.scan_pts_local[:, 1].unsqueeze(0)  # (1, 15)

        wx = base_xy[:, 0:1] + cos_y * lx - sin_y * ly
        wy = base_xy[:, 1:2] + sin_y * lx + cos_y * ly
        world_pts = torch.stack([wx, wy], dim=-1)  # (B, 15, 2)

        z_scan = self._get_ground_height_torch(world_pts)  # (B, 15)
        scan_rel = (z_scan - z_ground_center.unsqueeze(-1)).clamp(-0.5, 0.5)

        # Simulate realistic depth-camera / elevation-map noise during training
        if self.dr_enabled:
            scan_rel = scan_rel + torch.randn_like(scan_rel) * 0.015

        return scan_rel, z_ground_center

    def _make_specs(self):
        B = (self.num_envs,)
        self.action_spec = Composite({
            "agents": Composite({
                "action": Bounded(
                    low=-1.0, high=1.0,
                    shape=(*B, self.n_agents, self.n_actions),
                    device=self.device, dtype=torch.float32
                )
            }, shape=(*B, self.n_agents))
        }, shape=B)

        self.observation_spec = Composite({
            "agents": Composite({
                "observation": UnboundedContinuous(
                    shape=(*B, self.n_agents, self.obs_dim),
                    device=self.device, dtype=torch.float32
                )
            }, shape=(*B, self.n_agents))
        }, shape=B)

        self.reward_spec = Composite({
            "agents": Composite({
                "reward": UnboundedContinuous(
                    shape=(*B, self.n_agents, 1),
                    device=self.device, dtype=torch.float32
                )
            }, shape=(*B, self.n_agents))
        }, shape=B)

        self.done_spec = Composite({
            "done": Categorical(2, shape=(*B, 1), dtype=torch.bool, device=self.device),
            "terminated": Categorical(2, shape=(*B, 1), dtype=torch.bool, device=self.device),
            "truncated": Categorical(2, shape=(*B, 1), dtype=torch.bool, device=self.device),
            "agents": Composite({
                "done": Categorical(2, shape=(*B, self.n_agents, 1), dtype=torch.bool, device=self.device),
                "terminated": Categorical(2, shape=(*B, self.n_agents, 1), dtype=torch.bool, device=self.device),
                "truncated": Categorical(2, shape=(*B, self.n_agents, 1), dtype=torch.bool, device=self.device),
            }, shape=(*B, self.n_agents))
        }, shape=B)

    @staticmethod
    def _quat_to_euler_and_body_vel(quat: torch.Tensor, lin_vel_world: torch.Tensor):
        """
        Converts MuJoCo quaternion [w, x, y, z] into (roll, pitch, yaw)
        and rotates world linear velocity into the robot's local body frame.
        """
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

        # Roll (x-axis)
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = torch.atan2(sinr_cosp, cosr_cosp)

        # Pitch (y-axis)
        sinp = torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)
        pitch = torch.asin(sinp)

        # Yaw (z-axis)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = torch.atan2(siny_cosp, cosy_cosp)

        # Rotate world linear velocity into body frame via conjugate quaternion
        q_vec = torch.stack([-x, -y, -z], dim=-1)
        t = 2.0 * torch.cross(q_vec, lin_vel_world, dim=-1)
        lin_vel_body = lin_vel_world + w.unsqueeze(-1) * t + torch.cross(q_vec, t, dim=-1)

        return roll, pitch, yaw, lin_vel_body

    def _sample_commands(self, reset_mask: torch.Tensor):
        """Samples omnidirectional reference commands [v_x^ref, v_y^ref, w_z^ref, z_ref]."""
        n_reset = int(reset_mask.sum().item())
        if n_reset == 0:
            return
        vx_ref = torch.empty(n_reset, device=self.device).uniform_(-0.6, 1.2)
        vy_ref = torch.empty(n_reset, device=self.device).uniform_(-0.6, 0.6)
        wz_ref = torch.empty(n_reset, device=self.device).uniform_(-0.6, 0.6)
        z_ref = torch.full((n_reset,), self.default_z_ref, device=self.device)

        self.commands[reset_mask, 0] = vx_ref
        self.commands[reset_mask, 1] = vy_ref
        self.commands[reset_mask, 2] = wz_ref
        self.commands[reset_mask, 3] = z_ref

    def _reset(self, tensordict=None):
        if tensordict is not None and "_reset" in tensordict:
            reset_mask = tensordict.get("_reset").squeeze(-1)
        else:
            reset_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        self.step_counts.masked_fill_(reset_mask.unsqueeze(-1), 0)
        self.prev_actions.masked_fill_(reset_mask.view(self.num_envs, 1, 1), 0.0)
        self._sample_commands(reset_mask)

        reset_mask_np = reset_mask.cpu().numpy()

        def _reset_env(i):
            if reset_mask_np[i]:
                d = self.datas[i]
                mujoco.mj_resetData(self.model, d)
                d.qpos[:] = self.qpos_init
                d.qvel[:] = self.qvel_init

                if self.random_spawn:
                    sx = np.random.uniform(-self.spawn_radius, self.spawn_radius)
                    sy = np.random.uniform(-self.spawn_radius, self.spawn_radius)
                    d.qpos[0] = sx
                    d.qpos[1] = sy
                    d.qpos[2] = self._get_ground_height_np(sx, sy) + self.default_z_ref + 0.06
                else:
                    d.qpos[2] = self._get_ground_height_np(d.qpos[0], d.qpos[1]) + self.default_z_ref + 0.02

                d.qpos[7:19] += np.random.uniform(-self.noise_pos_range, self.noise_pos_range, size=12)
                d.qvel[6:18] += np.random.uniform(-self.noise_vel_range, self.noise_vel_range, size=12)
                mujoco.mj_forward(self.model, d)
            self._qpos_buf[i] = self.datas[i].qpos
            self._qvel_buf[i] = self.datas[i].qvel

        list(self.executor.map(_reset_env, range(self.num_envs)))

        qpos = torch.from_numpy(self._qpos_buf).to(self.device)
        qvel = torch.from_numpy(self._qvel_buf).to(self.device)

        obs, _, _, _, _, _ = self._build_obs_and_state(qpos, qvel)
        done = torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)
        done_agents = done.unsqueeze(1).repeat(1, self.n_agents, 1)

        return TensorDict({
            "agents": TensorDict({
                "observation": obs,
                "done": done_agents,
                "terminated": done_agents,
                "truncated": done_agents,
            }, batch_size=(self.num_envs, self.n_agents), device=self.device),
            "done": done,
            "terminated": done,
            "truncated": done,
        }, batch_size=self.batch_size, device=self.device)

    def _step(self, tensordict):
        raw_actions = tensordict["agents", "action"].nan_to_num(nan=0.0).clamp(-1.0, 1.0)

        leg_actions = raw_actions[:, 0:4, :]
        coord_action = raw_actions[:, 4, :]

        front_scale = 1.0 + 0.25 * coord_action[:, 0:1].unsqueeze(-1)
        hind_scale = 1.0 + 0.25 * coord_action[:, 1:2].unsqueeze(-1)
        leg_scales = torch.cat([front_scale, front_scale, hind_scale, hind_scale], dim=1)

        modulated_leg_actions = (leg_actions * leg_scales).reshape(self.num_envs, 12)
        target_joint_pos = self.q_homing + modulated_leg_actions * self.action_scale
        self._ctrl_buf[:] = target_joint_pos.detach().cpu().numpy()

        foot_attr = self._front_foot_source
        fl_id, fr_id = self._front_foot_ids

        def _step_env(i):
            d = self.datas[i]
            d.ctrl[:] = self._ctrl_buf[i]
            mujoco.mj_step(self.model, d, nstep=self.decimation)
            self._qpos_buf[i] = d.qpos
            self._qvel_buf[i] = d.qvel
            xpos_arr = getattr(d, foot_attr)
            self._front_feet_pos_buf[i, 0] = xpos_arr[fl_id]
            self._front_feet_pos_buf[i, 1] = xpos_arr[fr_id]

        list(self.executor.map(_step_env, range(self.num_envs)))

        qpos = torch.from_numpy(self._qpos_buf).to(self.device)
        qvel = torch.from_numpy(self._qvel_buf).to(self.device)
        front_feet_pos = torch.from_numpy(self._front_feet_pos_buf).to(self.device)  # (B, 2, 3)

        self.step_counts += 1

        has_nan = torch.isnan(qpos).any(dim=-1) | torch.isnan(qvel).any(dim=-1)
        if has_nan.any():
            qpos = qpos.nan_to_num(nan=0.0)
            qvel = qvel.nan_to_num(nan=0.0)
            front_feet_pos = front_feet_pos.nan_to_num(nan=0.0)
            qpos[has_nan, 3] = 1.0

        obs, roll, pitch, lin_vel_body, scan_rel, z_ground_center = self._build_obs_and_state(qpos, qvel)

        z_rel = qpos[:, 2] - z_ground_center

        # Estimate local terrain pitch from front (+0.5m) vs back (-0.4m) scan rows
        # Positive MuJoCo pitch = nose down, so uphill (+z front) corresponds to negative pitch
        scan_grid = scan_rel.view(self.num_envs, 5, 3)
        z_front = scan_grid[:, 3, :].mean(dim=-1)  # x = +0.50m
        z_back = scan_grid[:, 0, :].mean(dim=-1)   # x = -0.40m
        terrain_pitch = -torch.atan2(z_front - z_back, torch.tensor(0.90, device=self.device))

        # Front foot clearance above local floor: z_foot - z_ground(x_foot, y_foot)
        z_ground_front_feet = self._get_ground_height_torch(front_feet_pos[..., 0:2])  # (B, 2)
        front_feet_clearance = front_feet_pos[..., 2] - z_ground_front_feet            # (B, 2)

        # Max positive obstacle/step elevation in the front scan rows (x = +0.20m, +0.50m)
        front_obstacle_height = scan_grid[:, 2:4, :].reshape(self.num_envs, -1).max(dim=-1).values.clamp(min=0.0)

        unhealthy = (
            has_nan
            | (torch.abs(roll) > self.roll_th)
            | (torch.abs(pitch) > self.pitch_th)
            | (z_rel < self.z_min)
        )

        terminated_env = unhealthy.unsqueeze(-1)
        truncated_env = (self.step_counts >= self.max_steps)
        done_env = terminated_env | truncated_env

        reward_val = self._compute_shared_reward(
            qpos=qpos,
            qvel=qvel,
            z_rel=z_rel,
            lin_vel_body=lin_vel_body,
            roll=roll,
            pitch=pitch,
            terrain_pitch=terrain_pitch,
            front_feet_clearance=front_feet_clearance,
            front_obstacle_height=front_obstacle_height,
            raw_actions=raw_actions,
            coord_action=coord_action,
            unhealthy=unhealthy,
        )
        rewards = reward_val.view(self.num_envs, 1, 1).repeat(1, self.n_agents, 1)

        self.prev_actions.copy_(raw_actions)

        terminated_agents = terminated_env.unsqueeze(1).repeat(1, self.n_agents, 1)
        truncated_agents = truncated_env.unsqueeze(1).repeat(1, self.n_agents, 1)
        done_agents = done_env.unsqueeze(1).repeat(1, self.n_agents, 1)

        return TensorDict({
            "agents": TensorDict({
                "observation": obs,
                "reward": rewards,
                "done": done_agents,
                "terminated": terminated_agents,
                "truncated": truncated_agents,
            }, batch_size=(self.num_envs, self.n_agents), device=self.device),
            "done": done_env,
            "terminated": terminated_env,
            "truncated": truncated_env,
        }, batch_size=self.batch_size, device=self.device)

    def _compute_shared_reward(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        z_rel: torch.Tensor,
        lin_vel_body: torch.Tensor,
        roll: torch.Tensor,
        pitch: torch.Tensor,
        terrain_pitch: torch.Tensor,
        front_feet_clearance: torch.Tensor,
        front_obstacle_height: torch.Tensor,
        raw_actions: torch.Tensor,
        coord_action: torch.Tensor,
        unhealthy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Single shared team reward (Shape: (B,)).
        Pitch penalty is slope-compensated so climbing/descending stairs is not penalized.
        Includes a normalized front-foot obstacle clearance penalty in [0, 1).
        """
        v_xy_err_sq = torch.sum((self.commands[:, 0:2] - lin_vel_body[:, 0:2]) ** 2, dim=-1)
        r_lin_vel = torch.exp(-v_xy_err_sq / 0.25)

        w_z = qvel[:, 5]
        w_z_err_sq = (self.commands[:, 2] - w_z) ** 2
        r_ang_vel = torch.exp(-w_z_err_sq / 0.25)

        z_target = self.commands[:, 3] + 0.04 * coord_action[:, 2]
        p_height = 1.0 - torch.exp(-((z_rel - z_target) ** 2) / 0.025)

        p_lin_vel_z = 1.0 - torch.exp(-(lin_vel_body[:, 2] ** 2) / 0.25)

        # Slope-compensated pitch penalty
        pitch_err = pitch - terrain_pitch
        p_roll_pitch = 1.0 - torch.exp(-((roll ** 2) + (pitch_err ** 2)) / 0.25)

        q_diff = qpos[:, 7:19] - self.q_homing
        p_pose = 1.0 - torch.exp(-torch.sum(q_diff ** 2, dim=-1) / 4.0)

        p_action_rate = 1.0 - torch.exp(-torch.sum((raw_actions - self.prev_actions) ** 2, dim=(-1, -2)) / 5.0)

        # Normalized front-leg obstacle clearance penalty in [0, 1):
        # Active when a positive obstacle/step (> 2 cm) is detected in the front height-scan.
        # Penalizes front feet whose z-height above the floor falls short of (obstacle_height + 5 cm).
        obstacle_mask = (front_obstacle_height > 0.02).float()
        target_clearance = ((front_obstacle_height + 0.05).clamp(max=0.30) * obstacle_mask).unsqueeze(-1)
        clearance_shortfall_sq = (torch.clamp(target_clearance - front_feet_clearance, min=0.0) ** 2).mean(dim=-1)
        p_front_clearance = 1.0 - torch.exp(-clearance_shortfall_sq / 0.015)

        total_reward = (
            2.0 * r_lin_vel
            + 1.0 * r_ang_vel
            - 1.5 * p_height
            - 0.4 * p_lin_vel_z
            - 1.0 * p_roll_pitch
            - 0.25 * p_pose
            - 0.2 * p_action_rate
            - 0.8 * p_front_clearance
        )

        return torch.where(unhealthy, total_reward - 5.0, total_reward)

    def _build_obs_and_state(self, qpos: torch.Tensor, qvel: torch.Tensor):
        """
        Constructs R^48 base obs + 3 prev coord actions + 15 height-scan + 5 agent ID = 71 features.
        """
        quat = qpos[:, 3:7] / (torch.norm(qpos[:, 3:7], dim=-1, keepdim=True) + 1e-8)
        roll, pitch, yaw, lin_vel_body = self._quat_to_euler_and_body_vel(quat, qvel[:, 0:3])

        ang_vel_body = qvel[:, 3:6]
        orient_angles = torch.stack([roll, pitch], dim=-1)

        joint_pos = qpos[:, 7:19] - self.q_homing
        joint_vel = qvel[:, 6:18]
        prev_leg_actions = self.prev_actions[:, 0:4, :].reshape(self.num_envs, 12)
        prev_coord_actions = self.prev_actions[:, 4, :]

        # Local 5x3 height-scan
        scan_rel, z_ground_center = self._get_height_scan(qpos[:, 0:2], yaw)

        if self.dr_enabled:
            lin_vel_body = lin_vel_body + torch.randn_like(lin_vel_body) * 0.02
            ang_vel_body = ang_vel_body + torch.randn_like(ang_vel_body) * 0.03
            orient_angles = orient_angles + torch.randn_like(orient_angles) * 0.01

        obs_48 = torch.cat([
            lin_vel_body,       # 3
            ang_vel_body,       # 3
            orient_angles,      # 2
            joint_pos,          # 12
            joint_vel * 0.1,    # 12
            prev_leg_actions,   # 12
            self.commands,      # 4
        ], dim=-1)

        global_obs = torch.cat([obs_48, prev_coord_actions, scan_rel], dim=-1).clamp(-50.0, 50.0)
        obs_expanded = global_obs.unsqueeze(1).expand(-1, self.n_agents, -1)
        full_obs = torch.cat([obs_expanded, self.agent_ids], dim=-1)

        return full_obs, roll, pitch, lin_vel_body, scan_rel, z_ground_center

    def _set_seed(self, seed: int):
        np.random.seed(seed)
        torch.manual_seed(seed)