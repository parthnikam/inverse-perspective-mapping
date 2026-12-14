"""URDF XML kinematic tree parser and rover SensorRig builder."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path

import numpy as np

from ..geometry import Transform3D
from ..types import SensorRig


def _parse_vec(text: str | None, expected_len: int, default: tuple[float, ...]) -> tuple[float, ...]:
    if not text or not text.strip():
        return default
    parts = [float(v) for v in text.strip().split()]
    if len(parts) != expected_len:
        raise ValueError(f"Expected {expected_len} floats in URDF attribute, got {len(parts)}: {text!r}")
    return tuple(parts)


class URDFTree:
    """Kinematic transform tree parsed from a URDF XML file."""

    def __init__(self, links: set[str], edges: dict[str, list[tuple[str, Transform3D]]]) -> None:
        self.links = sorted(links)
        self._link_set = set(links)
        self._edges = edges

    @classmethod
    def from_file(cls, urdf_path: Path) -> URDFTree:
        if not urdf_path.is_file():
            raise FileNotFoundError(f"URDF file not found: {urdf_path}")
        return cls.from_xml_string(urdf_path.read_text(encoding="utf-8"))

    @classmethod
    def from_xml_string(cls, xml_text: str) -> URDFTree:
        root = ET.fromstring(xml_text)
        links: set[str] = set()
        edges: dict[str, list[tuple[str, Transform3D]]] = {}

        for link_el in root.findall("link"):
            name = (link_el.attrib.get("name") or "").strip().lstrip("/")
            if name:
                links.add(name)

        for joint_el in root.findall("joint"):
            parent_el = joint_el.find("parent")
            child_el = joint_el.find("child")
            if parent_el is None or child_el is None:
                continue
            parent = (parent_el.attrib.get("link") or "").strip().lstrip("/")
            child = (child_el.attrib.get("link") or "").strip().lstrip("/")
            if not parent or not child:
                continue
            links.add(parent)
            links.add(child)

            origin_el = joint_el.find("origin")
            if origin_el is not None:
                xyz = _parse_vec(origin_el.attrib.get("xyz"), 3, (0.0, 0.0, 0.0))
                rpy = _parse_vec(origin_el.attrib.get("rpy"), 3, (0.0, 0.0, 0.0))
            else:
                xyz = (0.0, 0.0, 0.0)
                rpy = (0.0, 0.0, 0.0)

            t_pc = Transform3D.from_xyz_rpy(xyz, rpy)
            edges.setdefault(parent, []).append((child, t_pc))
            edges.setdefault(child, []).append((parent, t_pc.inverse()))

        return cls(links=links, edges=edges)

    def has_link(self, name: str) -> bool:
        return name.strip().lstrip("/") in self._link_set

    def get_transform(self, parent_link: str, child_link: str) -> Transform3D:
        """Return T_parent_child such that p_parent = T_parent_child.apply(p_child)."""
        src = parent_link.strip().lstrip("/")
        dst = child_link.strip().lstrip("/")
        if src not in self._link_set:
            raise KeyError(f"URDF link '{src}' not found. Available links: {self.links}")
        if dst not in self._link_set:
            raise KeyError(f"URDF link '{dst}' not found. Available links: {self.links}")
        if src == dst:
            return Transform3D.identity()

        visited = {src}
        queue: deque[tuple[str, Transform3D]] = deque([(src, Transform3D.identity())])
        while queue:
            cur, t_acc = queue.popleft()
            for nxt, t_step in self._edges.get(cur, ()):
                if nxt in visited:
                    continue
                t_next = t_acc.compose(t_step)
                if nxt == dst:
                    return t_next
                visited.add(nxt)
                queue.append((nxt, t_next))

        raise ValueError(f"No kinematic path between URDF links '{src}' and '{dst}'.")

    def resolve_link(
        self,
        explicit_name: str | None,
        exact_candidates: tuple[str, ...],
        keyword_groups: tuple[tuple[str, ...], ...] = (),
        role: str = "sensor",
        required: bool = True,
    ) -> str | None:
        """Resolve a link name by explicit override, exact candidates, or keyword match."""
        if explicit_name is not None:
            clean = explicit_name.strip().lstrip("/")
            if not self.has_link(clean):
                raise KeyError(
                    f"Specified {role} link '{clean}' does not exist in URDF. Available links: {self.links}"
                )
            return clean

        for cand in exact_candidates:
            if self.has_link(cand):
                return cand

        for kw_group in keyword_groups:
            matches = [lnk for lnk in self.links if all(kw in lnk.lower() for kw in kw_group)]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                non_opt = [m for m in matches if "optical" not in m.lower()]
                if len(non_opt) == 1:
                    return non_opt[0]
                return min(matches, key=len)

        if required:
            raise KeyError(
                f"Could not auto-detect {role} link in URDF. Available links: {self.links}"
            )
        return None


def infer_cam_convention_from_link(link_name: str, explicit_convention: str | None = None) -> str:
    """Infer whether a URDF camera link is optical-frame or ROS camera_link."""
    if explicit_convention is not None:
        return explicit_convention
    if "optical" in link_name.lower():
        return "optical"
    return "ros"


def build_sensor_rig_from_urdf(
    urdf_path: Path,
    *,
    camera_names: tuple[str, ...] = ("left", "right"),
    camera_link: str | None = None,
    stereo_baseline_m: float = 0.0,
    base_height_m: float | None = None,
    default_cam_height_m: float = 0.72,
    require_lidar: bool = True,
) -> SensorRig:
    """Parse a URDF file and resolve rover sensor transforms relative to base_link.

    Uses `livox_frame` (or fallback LiDAR links) for LiDAR and a single shared camera
    mount link (e.g. `zedxone_camera_link` / `camera_link`) for cameras mounted on
    either side.
    """
    tree = URDFTree.from_file(urdf_path)

    resolved_base = tree.resolve_link(
        None,
        exact_candidates=("base_link", "chassis_link", "base", "rover_base"),
        keyword_groups=(("base", "link"), ("chassis",)),
        role="base",
        required=True,
    )
    assert resolved_base is not None

    resolved_ground = tree.resolve_link(
        None,
        exact_candidates=("base_footprint", "ground_link", "footprint"),
        keyword_groups=(("footprint",), ("ground",)),
        role="ground",
        required=False,
    )

    resolved_gps = tree.resolve_link(
        None,
        exact_candidates=("gps_link", "gnss_link", "navsat_link", "gps"),
        keyword_groups=(("gps",), ("gnss",), ("navsat",)),
        role="gps",
        required=True,
    )
    assert resolved_gps is not None

    resolved_lidar = tree.resolve_link(
        None,
        exact_candidates=("livox_frame", "velodyne", "lidar_link", "os_sensor", "hesai_lidar", "rslidar", "lidar"),
        keyword_groups=(("livox",), ("velodyne",), ("lidar",), ("ouster",), ("os_sensor",), ("hesai",)),
        role="lidar",
        required=require_lidar,
    )

    resolved_imu = tree.resolve_link(
        None,
        exact_candidates=("imu_link", "imu"),
        keyword_groups=(("imu",),),
        role="imu",
        required=False,
    )

    t_base_gps = tree.get_transform(resolved_base, resolved_gps)
    t_base_lidar = (
        tree.get_transform(resolved_base, resolved_lidar)
        if resolved_lidar is not None
        else Transform3D.identity()
    )
    t_base_imu = (
        tree.get_transform(resolved_base, resolved_imu)
        if resolved_imu is not None
        else Transform3D.identity()
    )

    camera_transforms: dict[str, Transform3D] = {}
    camera_heights: dict[str, float] = {}
    resolved_cam_links: dict[str, str] = {}

    if camera_names:
        resolved_cam = tree.resolve_link(
            camera_link,
            exact_candidates=("zedxone_camera_link", "camera_link", "zed_camera_link", "cam_link"),
            keyword_groups=(("camera", "link"), ("cam", "link"), ("camera",)),
            role="camera",
            required=True,
        )
        assert resolved_cam is not None

        t_base_cam_center = tree.get_transform(resolved_base, resolved_cam)
        if base_height_m is not None:
            center_height = float(base_height_m + t_base_cam_center.t[2])
        elif resolved_ground is not None:
            center_height = float(tree.get_transform(resolved_ground, resolved_cam).t[2])
        else:
            center_height = float(default_cam_height_m)

        half_b = 0.5 * float(stereo_baseline_m)
        for cam_name in camera_names:
            lower = cam_name.lower()
            if lower == "left":
                y_offset = half_b
            elif lower == "right":
                y_offset = -half_b
            else:
                y_offset = 0.0

            t_local = Transform3D(
                R=np.eye(3, dtype=np.float64),
                t=np.array([0.0, y_offset, 0.0], dtype=np.float64),
            )
            t_base_cam = t_base_cam_center.compose(t_local)
            camera_transforms[cam_name] = t_base_cam
            camera_heights[cam_name] = float(center_height + (t_base_cam.t[2] - t_base_cam_center.t[2]))
            resolved_cam_links[cam_name] = resolved_cam

    return SensorRig(
        base_link=resolved_base,
        T_base_gps=t_base_gps,
        T_base_lidar=t_base_lidar,
        T_base_imu=t_base_imu,
        camera_transforms=camera_transforms,
        camera_heights=camera_heights,
        camera_links=resolved_cam_links,
        ground_link=resolved_ground,
        has_lidar=(resolved_lidar is not None),
    )
