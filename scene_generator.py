import os
import numpy as np
from PIL import Image

ANYMAL_DIR = "../mujoco_menagerie/anybotics_anymal_c"
ASSETS_DIR = os.path.join(ANYMAL_DIR, "assets")


def create_terrain_scene(
    scene_name: str,
    seed: int,
    arena_radius: float = 20.0,   # 40m x 40m total
    max_height: float = 0.55,     # Peak Gaussian hill height (m)
    noise_amp: float = 0.04,      # High-frequency surface roughness (m)
    num_hills: int = 18,
    num_obstacles: int = 35,
    grid_res: int = 256,
):
    rng = np.random.default_rng(seed)

    # 1. Build 2D grid in [-arena_radius, +arena_radius]
    x = np.linspace(-arena_radius, arena_radius, grid_res)
    y = np.linspace(-arena_radius, arena_radius, grid_res)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)

    # 2. Add random 2D Gaussian hills & valleys
    for _ in range(num_hills):
        cx = rng.uniform(-arena_radius * 0.85, arena_radius * 0.85)
        cy = rng.uniform(-arena_radius * 0.85, arena_radius * 0.85)
        sigma = rng.uniform(1.5, 4.5)
        amp = rng.uniform(0.25, 1.0) * max_height
        Z += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma ** 2))

    # 3. Add surface noise (bumpiness)
    Z += rng.uniform(0.0, noise_amp, size=Z.shape)

    # Keep a small flat pad near (0, 0) for clean evaluation spawns
    center_dist = np.sqrt(X ** 2 + Y ** 2)
    flat_mask = np.clip((center_dist - 1.5) / 2.0, 0.0, 1.0)
    Z *= flat_mask

    # Normalize to [0, 255] grayscale PNG for MuJoCo <hfield> (saved in assets/)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    z_max_actual = max(float(Z.max()), 1e-4)
    img_arr = np.clip((Z / z_max_actual) * 255.0, 0, 255).astype(np.uint8)
    png_name = f"{scene_name}_hfield.png"
    png_path = os.path.join(ASSETS_DIR, png_name)
    Image.fromarray(img_arr).save(png_path)

    # 4. Generate low traversable obstacles (steps / beams / blocks)
    obstacle_xmls = []
    for i in range(num_obstacles):
        ox = rng.uniform(-arena_radius * 0.8, arena_radius * 0.8)
        oy = rng.uniform(-arena_radius * 0.8, arena_radius * 0.8)
        if np.hypot(ox, oy) < 2.5:  # Keep spawn center clear
            continue
        sx = rng.uniform(0.25, 1.0)
        sy = rng.uniform(0.25, 1.0)
        sz = rng.uniform(0.04, 0.11)  # 4cm–11cm traversable step height
        yaw = rng.uniform(0, 180)

        # Place obstacle flush on top of the local heightfield
        ix = int(np.clip((ox + arena_radius) / (2 * arena_radius) * (grid_res - 1), 0, grid_res - 1))
        iy = int(np.clip((oy + arena_radius) / (2 * arena_radius) * (grid_res - 1), 0, grid_res - 1))
        oz = float(Z[iy, ix]) + sz * 0.5

        obstacle_xmls.append(
            f'    <geom name="obs_{i}" type="box" pos="{ox:.2f} {oy:.2f} {oz:.3f}" '
            f'euler="0 0 {yaw:.1f}" size="{sx:.2f} {sy:.2f} {sz:.3f}" '
            f'rgba="0.55 0.35 0.25 1" friction="0.9 0.005 0.0001"/>'
        )

    obstacles_str = "\n".join(obstacle_xmls)

    # 5. Write MuJoCo XML scene
    xml_content = f"""<mujoco model="anymal_c {scene_name}">
  <include file="anymal_c.xml"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="25 25" reflectance="0.2"/>
    <hfield name="terrain" file="{png_name}" size="{arena_radius} {arena_radius} {z_max_actual:.4f} 0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 10" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="hfield" hfield="terrain" material="groundplane" pos="0 0 0" friction="0.9 0.005 0.0001"/>
{obstacles_str}
  </worldbody>
</mujoco>
"""
    xml_path = os.path.join(ANYMAL_DIR, f"{scene_name}.xml")
    with open(xml_path, "w") as f:
        f.write(xml_content)
    print(f"[OK] Created {xml_path} (max hill height: {z_max_actual:.2f}m)")


if __name__ == "__main__":
    # Training scene: broad mix of Gaussian hills, noise, and low obstacles
    create_terrain_scene("scene_train_rough", seed=42, max_height=0.50, noise_amp=0.04, num_hills=20, num_obstacles=40)
    # Inference scene: completely different seed, steeper hills, different obstacles
    create_terrain_scene("scene_eval_test", seed=999, max_height=0.65, noise_amp=0.05, num_hills=16, num_obstacles=30)