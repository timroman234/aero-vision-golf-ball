"""Aero-Vision Ball Analytics CLI entry point."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    """Main CLI entry point for Aero-Vision Ball Analytics."""
    parser = argparse.ArgumentParser(
        description="Aero-Vision Ball Analytics - CV Engineering Sandbox"
    )
    parser.add_argument(
        "command",
        choices=["app", "download", "test"],
        nargs="?",
        default="app",
        help="Command to run (default: app)"
    )

    args = parser.parse_args()

    project_root = Path(__file__).parent

    if args.command == "app":
        # Launch Streamlit app
        app_path = project_root / "frontend" / "app.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)])

    elif args.command == "download":
        # Download dataset
        from scripts.download_dataset import download_dataset
        download_dataset()

    elif args.command == "test":
        # Run tests
        subprocess.run([sys.executable, "-m", "pytest", str(project_root / "tests"), "-v"])


if __name__ == "__main__":
    main()
