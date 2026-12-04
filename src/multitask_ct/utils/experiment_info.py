"""Write a human-readable record of an experiment run."""

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def _to_serializable(value: Any) -> Any:
    """Convert common Python configuration values to JSON-compatible values."""
    if is_dataclass(value) and not isinstance(value, type):
        return _to_serializable(asdict(value))

    if isinstance(value, dict):
        return {
            str(key): _to_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    # Support values such as NumPy scalar types without requiring NumPy here.
    if hasattr(value, "item"):
        try:
            return _to_serializable(value.item())
        except (TypeError, ValueError):
            pass

    # Last-resort representation for values such as torch.device.
    return str(value)


def save_experiment_info(
    output_dir: str | Path,
    *,
    experiment_type: str,
    experiment_name: str,
    dataset_config,
    loader_config,
    model_info: dict,
    restoration_info: dict,
    training_info: dict | None = None,
    notes: str | None = None,
) -> Path:
    """Save the resolved configuration and experiment description to a TXT file.

    Parameters
    ----------
    output_dir:
        Directory where the experiment outputs are stored.
    experiment_type:
        Experiment family, for example
        ``"prior_guided_image_restoration"``.
    experiment_name:
        Human-readable name for this particular run.
    dataset_config:
        Final ``DatasetConfig`` used to generate/load the data.
    loader_config:
        Final ``LoaderConfig`` used to select and batch samples.
    model_info:
        Description of the model, architecture, and checkpoint paths.
    restoration_info:
        Description of the restoration/reconstruction method and its parameters.
    training_info:
        Optional training details associated with the checkpoint.
    notes:
        Optional free-form notes about the run.

    Returns
    -------
    pathlib.Path
        Path to the written ``experiment_info.txt`` file.

    Raises
    ------
    FileExistsError
        If ``experiment_info.txt`` already exists in ``output_dir``. This avoids
        silently replacing the record of a previous run.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    info_path = output_path / "experiment_info.txt"

    experiment_info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": {
            "type": experiment_type,
            "name": experiment_name,
        },
        "data_generation": _to_serializable(dataset_config),
        "data_loading": _to_serializable(loader_config),
        "model": _to_serializable(model_info),
        "restoration": _to_serializable(restoration_info),
        "training": _to_serializable(training_info or {}),
        "notes": notes,
    }

    text = json.dumps(
        experiment_info,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    # Use exclusive creation so an existing run record is never overwritten.
    with info_path.open("x", encoding="utf-8") as file:
        file.write(text)
        file.write("\n")

    return info_path