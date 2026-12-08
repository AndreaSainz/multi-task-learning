import numpy as np
import tomosipo as ts
from numbers import Integral


def ct_operator(H, W, angle_range, num_angles, geometry, **geometry_params):
    """
    Create a CT operator using the specified acquisition geometry.

    Parameters
    ----------
    H : int
        Height of the reconstruction volume.

    W : int
        Width of the reconstruction volume.

    angle_range : tuple of float
        Angular range of the acquisition in radians, specified as
        (start_angle, end_angle).

    num_angles : int
        Number of projection angles.

    geometry : str
        CT acquisition geometry to use. Supported geometries are:

        - "parallel" : Parallel-beam geometry.
        - "fan" : 2D fan-beam geometry represented by a cone geometry with one detector row.
        - "cone" : Cone-beam geometry. 

        The value is converted to lowercase before selecting the geometry,
        so capitalization does not matter.

    **geometry_params
        Additional geometry-specific parameters required by the selected
        acquisition geometry. The required parameters depend on the value
        of geometry and are passed directly to the corresponding
        TomoSipo projection geometry constructor.

        For example, fan-beam and cone-beam geometries may require additional
        parameters such as source-detector distances or detector dimensions.

    Returns
    -------
    tomoSipo.operator
        TomoSipo CT operator corresponding to the selected acquisition
        geometry.

    Raises
    ------
    TypeError
        If a dimension or ``num_angles`` is not an integer, or if
        ``geometry`` is not a string.
    ValueError
        If dimensions or ``num_angles`` are not positive, ``angle_range``
        is invalid, or the geometry name is unsupported. Also raised if
        geometry parameters are supplied for parallel geometry.
    """

    volume_depth = geometry_params.pop("volume_depth", 1)
    detector_shape = geometry_params.pop("detector_shape", None)

    for name, value in (("H", H), ("W", W), ("num_angles", num_angles), ("volume_depth", volume_depth)):
        if not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
    
    if not isinstance(angle_range, (tuple, list)) or len(angle_range) != 2:
        raise ValueError("angle_range must contain exactly two values.")

    try:
        start_angle, end_angle = map(float, angle_range)
    except (TypeError, ValueError) as error:
        raise ValueError("angle_range values must be numeric.") from error

    if not np.isfinite(start_angle) or not np.isfinite(end_angle):
        raise ValueError("angle_range values must be finite.")

    if start_angle == end_angle:
        raise ValueError("angle_range start and end values must differ.")

    if not isinstance(geometry, str):
        raise TypeError("geometry must be a string.")

    #no spaces or upper case letters
    geometry = geometry.strip().lower()
    supported_geometries = {"parallel", "fan", "cone"}


    if geometry not in supported_geometries:
        choices = ", ".join(sorted(supported_geometries))
        raise ValueError(
            f"Unknown geometry {geometry!r}. Choose one of: {choices}.")

    if geometry == "parallel" and geometry_params:
        names = ", ".join(sorted(geometry_params))
        raise ValueError( "geometry_params are only accepted for 'fan' and 'cone' " f"geometries; received: {names}.")

    if detector_shape is None:
        if volume_depth > 1:
            raise ValueError("detector_shape must be specified when volume_depth > 1.")
        detector_shape = (1, H)
    elif (not isinstance(detector_shape, (tuple, list)) or len(detector_shape) != 2):
        raise ValueError("detector_shape must contain (rows, columns).")

    if detector_shape is not None:
        for size in detector_shape:
            if isinstance(size, bool) or not isinstance(size, Integral):
                raise TypeError("detector_shape values must be integers.")
            if size <= 0:
                raise ValueError("detector_shape values must be positive.")
        detector_shape = tuple(int(size) for size in detector_shape)

    if geometry == "fan" and (volume_depth != 1 or detector_shape[0] != 1):
        raise ValueError(
            "fan geometry requires volume_depth=1 and one detector row.")

    



    # Define projection angles
    angles = np.linspace(start_angle, end_angle, int(num_angles), endpoint=True)    

    if geometry == "parallel":
        pg = ts.parallel(angles=angles, shape=(1, int(H)))
        # Define CT volume geometry
        vg = ts.volume(shape=(1, H, W))

    elif geometry in {"fan", "cone"}:
        pg = ts.cone( angles=angles, shape=detector_shape, **geometry_params)
        vg = ts.volume(shape=(volume_depth, H, W))


    # Create CT operator
    A = ts.operator(vg, pg)

    return A