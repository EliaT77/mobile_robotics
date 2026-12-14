import os
import numpy as np
from PIL import Image

ANYMAL_DIR = "../mujoco_menagerie/anybotics_anymal_c"
ASSETS_DIR = os.path.join(ANYMAL_DIR, "assets")


def _add_stair_bridge(
    Z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    cx: float,
    cy: float,
    n_steps: int,
    step_depth: float,
    step_height: float,
    landing_len: float,
    width: float,
    along_x: bool = True,
    direction: int = 1,  # +1 = sale e scende (ponte), -1 = scende e risale (sottopasso)
):
    """Disegna una rampa di scale simmetrica (salita -> pianerottolo -> discesa o viceversa)."""
    u = (X - cx) if along_x else (Y - cy)
    v = (Y - cy) if along_x else (X - cx)

    half_w = width * 0.5
    half_land = landing_len * 0.5
    total_half_len = half_land + n_steps * step_depth

    in_footprint = (np.abs(u) <= total_half_len) & (np.abs(v) <= half_w)
    dist_from_land = np.maximum(0.0, np.abs(u) - half_land)

    # Livello del gradino: n_steps sul pianerottolo, scende fino a 1 sul bordo esterno
    step_idx = n_steps - np.floor(dist_from_land / step_depth)
    step_idx = np.clip(step_idx, 0, n_steps)

    delta_z = direction * step_idx * step_height
    Z[in_footprint] += delta_z[in_footprint]


def create_stairs_terrain_scene(
    scene_name: str,
    seed: int,
    arena_radius: float = 16.0,   # 32m x 32m
    grid_res: int = 512,          # ~6.25 cm/pixel -> gradini nitidi
    base_level: float = 0.65,     # Livello base del terreno (permette scale in discesa e buche)
    noise_amp: float = 0.025,     # Rugosità superficiale (2.5 cm)
    num_up_stairs: int = 8,
    num_down_stairs: int = 6,
    num_holes: int = 25,
):
    rng = np.random.default_rng(seed)

    x = np.linspace(-arena_radius, arena_radius, grid_res)
    y = np.linspace(-arena_radius, arena_radius, grid_res)
    X, Y = np.meshgrid(x, y)

    # 1. Terreno base pianeggiante + rumore superficiale (non liscio)
    Z = np.full_like(X, base_level, dtype=np.float32)
    Z += rng.uniform(-noise_amp * 0.5, noise_amp * 0.5, size=Z.shape).astype(np.float32)

    placed_centers = [(0.0, 0.0)]  # Mantieni libera la zona di spawn centrale

    def _sample_free_center(min_dist: float):
        for _ in range(100):
            cx = float(rng.uniform(-arena_radius + 3.5, arena_radius - 3.5))
            cy = float(rng.uniform(-arena_radius + 3.5, arena_radius - 3.5))
            if all(np.hypot(cx - px, cy - py) > min_dist for px, py in placed_centers):
                placed_centers.append((cx, cy))
                return cx, cy
        return None

    # 2. Scale che SALGONO e poi SCENDONO (a livello del terreno)
    for _ in range(num_up_stairs):
        pos = _sample_free_center(min_dist=5.0)
        if pos is None:
            continue
        _add_stair_bridge(
            Z, X, Y,
            cx=pos[0], cy=pos[1],
            n_steps=int(rng.integers(3, 6)),             # 3..5 gradini
            step_depth=float(rng.uniform(0.32, 0.42)),   # 32..42 cm pedata
            step_height=float(rng.uniform(0.09, 0.14)),  # 9..14 cm alzata
            landing_len=float(rng.uniform(1.0, 1.6)),    # pianerottolo centrale
            width=float(rng.uniform(2.2, 3.2)),
            along_x=bool(rng.integers(0, 2)),
            direction=+1,
        )

    # 3. Scale che SCENDONO e poi RISALGONO (avvallamenti a gradini)
    for _ in range(num_down_stairs):
        pos = _sample_free_center(min_dist=5.0)
        if pos is None:
            continue
        _add_stair_bridge(
            Z, X, Y,
            cx=pos[0], cy=pos[1],
            n_steps=int(rng.integers(3, 5)),             # 3..4 gradini in giù
            step_depth=float(rng.uniform(0.32, 0.42)),
            step_height=float(rng.uniform(0.08, 0.13)),
            landing_len=float(rng.uniform(1.0, 1.6)),
            width=float(rng.uniform(2.2, 3.2)),
            along_x=bool(rng.integers(0, 2)),
            direction=-1,
        )

    # 4. Buche sparse sul terreno pianeggiante
    for _ in range(num_holes):
        hx = float(rng.uniform(-arena_radius + 2.0, arena_radius - 2.0))
        hy = float(rng.uniform(-arena_radius + 2.0, arena_radius - 2.0))
        if np.hypot(hx, hy) < 2.5:
            continue
        radius = float(rng.uniform(0.35, 0.85))
        depth = float(rng.uniform(0.06, 0.14))
        dist_sq = (X - hx) ** 2 + (Y - hy) ** 2
        Z -= depth * np.exp(-dist_sq / (2.0 * (radius * 0.5) ** 2))

    # 5. Piazzola centrale pulita per spawn in valutazione (raggio 1.8m)
    center_dist = np.sqrt(X ** 2 + Y ** 2)
    flat_blend = np.clip((center_dist - 1.8) / 0.8, 0.0, 1.0)
    Z = base_level * (1.0 - flat_blend) + Z * flat_blend

    # Sposta minimo a >= 0 e normalizza in [0, 255] per MuJoCo <hfield>
    Z = Z - float(Z.min())
    z_max_actual = max(float(Z.max()), 1e-4)

    os.makedirs(ASSETS_DIR, exist_ok=True)
    img_arr = np.clip((Z / z_max_actual) * 255.0, 0, 255).astype(np.uint8)
    png_name = f"{scene_name}_hfield.png"
    png_path = os.path.join(ASSETS_DIR, png_name)
    Image.fromarray(img_arr).save(png_path)

    xml_content = f"""<mujoco model="anymal_c {scene_name}">
  <include file="anymal_c.xml"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.22 0.30 0.38" rgb2="0.14 0.18 0.24"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="32 32" reflectance="0.15"/>
    <hfield name="terrain" file="{png_name}" size="{arena_radius} {arena_radius} {z_max_actual:.4f} 0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="hfield" hfield="terrain" material="groundplane" pos="0 0 0" friction="0.9 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""
    xml_path = os.path.join(ANYMAL_DIR, f"{scene_name}.xml")
    with open(xml_path, "w") as f:
        f.write(xml_content)
    print(f"[OK] Created {xml_path} (z_range: 0.00m -> {z_max_actual:.2f}m)")


if __name__ == "__main__":
    create_stairs_terrain_scene("scene_train_stairs", seed=42)
    create_stairs_terrain_scene("scene_eval_stairs", seed=999, num_up_stairs=6, num_down_stairs=6, num_holes=20)