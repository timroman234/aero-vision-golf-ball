"""Download golf ball tracker dataset from Roboflow."""

import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow


def download_dataset(output_dir: str = "data/raw") -> Path:
    """
    Download the golf-ball-tracker-sksye/7 dataset from Roboflow.

    Args:
        output_dir: Directory to save the dataset (relative to project root)

    Returns:
        Path to the downloaded dataset
    """
    load_dotenv()

    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        raise ValueError("ROBOFLOW_API_KEY not found in environment variables")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace().project("golf-ball-tracker-sksye")
    version = project.version(7)

    # Get project root (parent of scripts directory)
    project_root = Path(__file__).parent.parent
    output_path = project_root / output_dir
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset to {output_path}...")
    dataset = version.download("yolov8", location=str(output_path))

    print(f"Dataset downloaded successfully to: {dataset.location}")
    return Path(dataset.location)


if __name__ == "__main__":
    download_dataset()
