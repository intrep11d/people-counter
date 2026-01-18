#!/usr/bin/env python3
"""
Setup Check Script

Run this script to verify that your installation is working correctly.
"""

import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Check Python version."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("✗ Python 3.8 or higher is required")
        return False

    print("✓ Python version is compatible")
    return True


def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'ultralytics',
        'cv2',
        'numpy',
        'torch',
        'scipy',
        'filterpy',
        'pandas',
        'yaml',
    ]

    missing = []

    for package in required_packages:
        try:
            if package == 'cv2':
                __import__('cv2')
            elif package == 'yaml':
                __import__('yaml')
            else:
                __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} not found")
            missing.append(package)

    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("\nInstall missing packages with:")
        print("  pip install -r requirements.txt")
        return False

    return True


def check_gpu():
    """Check if GPU is available."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✓ GPU available: {gpu_name}")
            return True
        else:
            print("ℹ No GPU detected (will use CPU)")
            return True
    except Exception as e:
        print(f"✗ Error checking GPU: {e}")
        return False


def check_file_structure():
    """Check if project structure is correct."""
    required_dirs = [
        'people_counter',
        'people_counter/core',
        'people_counter/tracking',
        'people_counter/utils',
        'configs',
        'data/input',
        'data/output',
        'data/logs',
    ]

    required_files = [
        'main.py',
        'requirements.txt',
        'README.md',
        'configs/default_config.yaml',
    ]

    all_good = True

    print("\nChecking project structure...")
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✓ {dir_path}/")
        else:
            print(f"✗ {dir_path}/ not found")
            all_good = False

    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} not found")
            all_good = False

    return all_good


def main():
    """Run all checks."""
    print("=" * 60)
    print("People Counter - Setup Check")
    print("=" * 60)
    print()

    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("GPU Support", check_gpu),
        ("File Structure", check_file_structure),
    ]

    results = []

    for name, check_func in checks:
        print(f"\n{name}:")
        print("-" * 40)
        result = check_func()
        results.append(result)

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    if all(results):
        print("\n✓ All checks passed!")
        print("\nYou're ready to start counting people!")
        print("\nQuick start:")
        print("  1. Place your video in data/input/")
        print("  2. Run: python main.py data/input/your_video.mp4")
        print("\nFor more information, see README.md")
        return 0
    else:
        print("\n✗ Some checks failed. Please review the errors above.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Ensure you're in the correct directory")
        return 1


if __name__ == '__main__':
    sys.exit(main())
