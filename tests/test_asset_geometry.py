import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.asset_geometry import transform_asset
from scripts.install_sam3d_bank import select
from sim.utils.collision import footprint
from sim.utils.outcome import static_yaw


@pytest.mark.parametrize("yaw", [0, 0.34, -1.53])
def test_rigid_gaussian_transform(yaw):
    points = np.array([[1., 2., 3.], [5., 3., 7.], [1., 3., 4.], [1., 2., 4.]])
    local = Rotation.from_euler("xyz", [0.21, -1.07, 0.43]).as_matrix()
    quat = Rotation.from_matrix(local).as_quat()[[3, 0, 1, 2]]
    xyz, quats = transform_asset(points, np.tile(quat, (4, 1)), 2.5, yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    basis = np.array([[c, s, 0], [0, 0, 1], [s, -c, 0]])
    np.testing.assert_allclose(xyz[1] - xyz[0], 2.5 * basis @ (points[1] - points[0]), atol=1e-6)
    np.testing.assert_allclose(xyz.min(0) + xyz.max(0), 0, atol=1e-6)
    # An anisotropic ellipsoid detects an unrotated or right-multiplied quaternion.
    variance = np.diag([0.2, 0.8, 2.3])
    expected = basis @ local @ variance @ local.T @ basis.T
    for q in quats:
        matrix = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        np.testing.assert_allclose(matrix @ variance @ matrix.T, expected, atol=1e-6)
    pose = Rotation.from_euler("y", -0.71).as_matrix() @ np.diag([1., -1., -1.])
    dx, dy, dz = np.ptp(xyz, axis=0)
    poly = footprint([22, -3, 0, dx, dz, dy, static_yaw(pose)])
    from shapely.geometry import Point
    for x, _, z in xyz @ pose.T:
        assert poly.distance(Point(22 + z, -3 - x)) < 1e-5


def test_shortlist_and_original_filter():
    rows = [dict(asset_id=f"test_{i:04d}", category="test", uniform_scale=1.,
                 usable=int(i < 2), curated=int(i == 0), yaw_rad=0.) for i in range(3)]
    assert select(rows, []) == rows[:1]
    assert select(rows, [], selection="original") == rows[:2]
    assert select(rows, ["test_0001"]) == [rows[1]]
    assert select(rows, [], include_rejected=True) == rows
    with pytest.raises(ValueError, match="manual filtering"):
        select(rows, ["test_0002"])
    with pytest.raises(ValueError, match="yaw"):
        select([dict(rows[0], yaw_rad=float("nan"))], [])
    legacy = [{k: v for k, v in row.items() if k not in ("curated", "yaw_rad")} for row in rows]
    assert select(legacy, []) == legacy[:2]
