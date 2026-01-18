"""Test basic installation and imports."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """Test that all main modules can be imported."""
    try:
        from people_counter.utils.config_manager import ConfigManager
        from people_counter.core.detector import PersonDetector
        from people_counter.tracking.sort import SORTTracker
        from people_counter.core.counter import PeopleCounter
        from people_counter.utils.visualization import Visualizer
        from people_counter.utils.logger import DataLogger
        from people_counter.core.video_processor import VideoProcessor
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def test_config():
    """Test configuration loading."""
    try:
        from people_counter.utils.config_manager import ConfigManager
        config = ConfigManager()
        print(f"✓ Configuration loaded from: {config.config_path}")
        return True
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False


def test_geometry():
    """Test geometry utilities."""
    try:
        from people_counter.utils import geometry

        # Test line intersection
        p1 = (0, 0)
        p2 = (10, 10)
        p3 = (0, 10)
        p4 = (10, 0)

        intersects = geometry.segments_intersect(p1, p2, p3, p4)
        assert intersects, "Lines should intersect"

        # Test distance calculation
        distance = geometry.distance((0, 0), (3, 4))
        assert abs(distance - 5.0) < 0.01, "Distance should be 5"

        print("✓ Geometry utilities working correctly")
        return True
    except Exception as e:
        print(f"✗ Geometry test error: {e}")
        return False


def main():
    """Run all tests."""
    print("Running installation tests...")
    print("-" * 50)

    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Geometry", test_geometry)
    ]

    results = []
    for name, test_func in tests:
        print(f"\nTesting {name}...")
        result = test_func()
        results.append(result)

    print("\n" + "=" * 50)
    print("Test Results")
    print("=" * 50)

    passed = sum(results)
    total = len(results)

    print(f"Passed: {passed}/{total}")

    if passed == total:
        print("\n✓ All tests passed! Installation is working correctly.")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed. Check errors above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
