"""Tunables. Change these, not the modules."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Layout:
    # Verified later by feasibility. Carton near both shoulders' forward reach.
    carton_pos: tuple[float, float, float] = (0.22, 0.0, 1.0521)
    # Near-edge band that actually tracks. Wider estimates in the brief do not:
    # a direct IK jump to |y|=0.24 stalls on a colliding branch. Creep from
    # (0.01, ±0.22, 1.10) covers this band.
    x_range: tuple[float, float] = (0.02, 0.06)
    y_left: tuple[float, float] = (0.18, 0.24)
    y_right: tuple[float, float] = (-0.24, -0.18)
    desk_margin: float = 0.03
    carton_margin: float = 0.03
    desk_height: float = 1.05
    wall_top_z: float = 1.202
    carry_clearance: float = 0.03  # object bottom above wall tops while crossing


@dataclass
class HandCfg:
    close_rate: float = 0.6  # rad/s
    touch_force: float = 0.3  # N, a finger counts as touching
    grasp_force: float = 0.2  # N, verified grasp
    squeeze_rad: float = 0.15  # ctrl - q cap; kp 3 => ~0.45 Nm
    opposition_thumb_q1: float = -1.06
    thumb_flex: float = 1.55
    finger_close: float = 1.45


@dataclass
class MotionCfg:
    control_hz: int = 20
    ik_pos_tol: float = 0.015
    ik_fine_tol: float = 0.006
    settle_speed: float = 0.02  # rad/s
    lift_m: float = 0.05
    hold_drift_m: float = 0.015
    slip_drift_m: float = 0.02
    pregrasp_m: float = 0.08


@dataclass
class SuccessCfg:
    rest_lin: float = 0.02
    rest_ang: float = 0.2
    rest_time: float = 1.0
    carton_pos_tol: float = 0.01
    carton_ang_tol_deg: float = 3.0
    inner_shrink: float = 0.01
    # inner half-extents of the stock carton, before shrink
    inner_half: tuple[float, float] = (0.146, 0.106)
    soft_vertex_fraction: float = 0.95


@dataclass
class Config:
    scene: Path = field(
        default_factory=lambda: Path.home()
        / ".local/share/openarm-discovery-private/openarm-sim/mjcf/scene.xml"
    )
    carton: str = "fixed"  # fixed | free
    desk_height_change: bool = False
    layout: Layout = field(default_factory=Layout)
    hand: HandCfg = field(default_factory=HandCfg)
    motion: MotionCfg = field(default_factory=MotionCfg)
    success: SuccessCfg = field(default_factory=SuccessCfg)
    max_resets: int | None = None
    wall_clock_limit: float | None = None
    render: bool = False
    image_size: tuple[int, int] = (240, 320)  # height, width stored
    render_size: tuple[int, int] = (480, 640)
    head_tilt: float = -0.9
    seed: int = 0


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is None:
        return cfg
    text = Path(path).read_text()
    # Tiny YAML subset: key: value, one level, plus nested via dots is not required.
    # Full configs are JSON-compatible YAML written by us. Use a stdlib parse.
    import json
    if str(path).endswith(".json"):
        raw = json.loads(text)
    else:
        raw = _loose_yaml(text)
    _apply(cfg, raw)
    return cfg


def _loose_yaml(text: str) -> dict:
    """Enough for our configs: nested maps, numbers, bools, null. No lists-of-maps."""
    root: dict = {}
    stack = [(-1, root)]
    for line in text.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, value = line.strip().partition(":")
        value = value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _cast(value)
    return root


def _cast(value: str):
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "None", "~"):
        return None
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")


def _apply(cfg: Config, raw: dict) -> None:
    if "carton" in raw:
        cfg.carton = str(raw["carton"])
    if "desk_height_change" in raw:
        cfg.desk_height_change = bool(raw["desk_height_change"])
    if "max_resets" in raw:
        cfg.max_resets = None if raw["max_resets"] is None else int(raw["max_resets"])
    if "wall_clock_limit" in raw:
        cfg.wall_clock_limit = None if raw["wall_clock_limit"] is None else float(raw["wall_clock_limit"])
    if "render" in raw:
        cfg.render = bool(raw["render"])
    if "seed" in raw:
        cfg.seed = int(raw["seed"])
    layout = raw.get("layout") or {}
    if "carton_pos" in layout:
        cfg.layout.carton_pos = tuple(layout["carton_pos"])  # type: ignore[assignment]
    if "desk_height" in layout:
        cfg.layout.desk_height = float(layout["desk_height"])
    if "x_range" in layout:
        cfg.layout.x_range = tuple(layout["x_range"])  # type: ignore[assignment]
