import pytest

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