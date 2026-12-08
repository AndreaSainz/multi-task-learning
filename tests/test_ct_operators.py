import pytest
import math
from multitask_ct.ct.operators import ct_operator


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"H": 0, "W": 10, "angle_range": (0, 1), "num_angles": 5,
          "geometry": "parallel"}, ValueError),
        ({"H": 10, "W": 10, "angle_range": (0, 1), "num_angles": 0,
          "geometry": "parallel"}, ValueError),
        ({"H": 10.5, "W": 10, "angle_range": (0, 1), "num_angles": 5,
          "geometry": "parallel"}, TypeError),
        ({"H": 10, "W": 10, "angle_range": (0, 1), "num_angles": 5,
          "geometry": "unknown"}, ValueError),
        ({"H": 10, "W": 10, "angle_range": (1, 1), "num_angles": 5,
          "geometry": "parallel"}, ValueError),
        ({"H": 10, "W": 10, "angle_range": (0, float("nan")),
          "num_angles": 5, "geometry": "parallel"}, ValueError),
    ],
)
def test_ct_operator_rejects_invalid_arguments(kwargs, error_type):
    with pytest.raises(error_type):
        ct_operator(**kwargs)


def test_parallel_geometry_rejects_geometry_parameters():
    with pytest.raises(ValueError, match="geometry_params"):
        ct_operator(
            H=10,
            W=10,
            angle_range=(0, 1),
            num_angles=5,
            geometry="parallel",
            source_distance=100,
        )

@pytest.mark.parametrize("geometry", ["parallel", " PARALLEL "])
def test_ct_operator_builds_parallel_operator_with_expected_shapes(geometry):
    height = 8
    width = 8
    num_angles = 5

    operator = ct_operator(
        H=height,
        W=width,
        angle_range=(0.0, math.pi),
        num_angles=num_angles,
        geometry=geometry,
    )

    assert tuple(operator.domain_shape) == (1, height, width)
    assert tuple(operator.range_shape) == (1, num_angles, height)

    assert tuple(operator.T.domain_shape) == tuple(operator.range_shape)
    assert tuple(operator.T.range_shape) == tuple(operator.domain_shape)

@pytest.mark.parametrize(
    ("geometry", "geometry_params"),
    [
        ("parallel", {}),
        ("cone", {"src_orig_dist": 10.0, "src_det_dist": 20.0}),
    ],
)
def test_ct_operator_builds_supported_geometries(
    geometry,
    geometry_params,
):
    height = 8
    width = 8
    num_angles = 5

    operator = ct_operator(
        H=height,
        W=width,
        angle_range=(0.0, math.pi),
        num_angles=num_angles,
        geometry=geometry,
        **geometry_params,
    )

    assert tuple(operator.domain_shape) == (1, height, width)
    assert tuple(operator.range_shape) == (1, num_angles, height)

def test_ct_operator_builds_3d_cone_geometry():
    operator = ct_operator(
        H=8,
        W=10,
        angle_range=(0.0, math.pi),
        num_angles=4,
        geometry="cone",
        volume_depth=3,
        detector_shape=(5, 7),
        src_orig_dist=10.0,
        src_det_dist=20.0,
    )

    assert tuple(operator.domain_shape) == (3, 8, 10)
    assert tuple(operator.range_shape) == (5, 4, 7)
    assert operator.range.is_cone

    assert tuple(operator.T.domain_shape) == (5, 4, 7)
    assert tuple(operator.T.range_shape) == (3, 8, 10)


def test_3d_cone_requires_detector_shape():
    with pytest.raises(ValueError, match="detector_shape"):
        ct_operator(
            H=8,
            W=10,
            angle_range=(0.0, math.pi),
            num_angles=4,
            geometry="cone",
            volume_depth=3,
            src_orig_dist=10.0,
            src_det_dist=20.0,
        )