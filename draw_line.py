#!/usr/bin/env python3
"""
Interactive Line Drawing Tool

Opens the first frame of a video and lets you draw a counting line by clicking two points.
The coordinates are then printed out for use with main.py.
"""

import cv2
import sys
from pathlib import Path
import argparse


class LineDrawer:
    """Interactive line drawing on video frame."""

    def __init__(self, image_path_or_video):
        """Initialize with image or video path."""
        self.image_path = image_path_or_video
        self.points = []
        self.drawing = False
        self.image = None
        self.display_image = None

    def load_frame(self):
        """Load first frame from video or image."""
        path = Path(self.image_path)

        # Check if it's a video file
        if path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.flv']:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                print(f"Error: Could not open video file: {path}")
                return False

            ret, frame = cap.read()
            cap.release()

            if not ret:
                print(f"Error: Could not read first frame from video")
                return False

            self.image = frame
        else:
            # Try to load as image
            self.image = cv2.imread(str(path))
            if self.image is None:
                print(f"Error: Could not load image: {path}")
                return False

        self.display_image = self.image.copy()
        return True

    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for drawing line."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 2:
                self.points.append((x, y))

                # Draw point
                cv2.circle(self.display_image, (x, y), 5, (0, 0, 255), -1)

                # If we have 2 points, draw the line
                if len(self.points) == 2:
                    cv2.line(self.display_image, self.points[0], self.points[1],
                            (255, 0, 0), 2)
                    cv2.arrowedLine(self.display_image, self.points[0], self.points[1],
                                   (255, 0, 0), 2, tipLength=0.03)

                cv2.imshow('Draw Counting Line', self.display_image)

        elif event == cv2.EVENT_MOUSEMOVE:
            # Show preview line if one point is already selected
            if len(self.points) == 1:
                temp_image = self.image.copy()
                cv2.circle(temp_image, self.points[0], 5, (0, 0, 255), -1)
                cv2.line(temp_image, self.points[0], (x, y), (255, 200, 0), 2)
                cv2.imshow('Draw Counting Line', temp_image)

    def draw_line(self):
        """Main function to draw line interactively."""
        if not self.load_frame():
            return None

        # Get frame dimensions
        height, width = self.image.shape[:2]

        # Create window
        cv2.namedWindow('Draw Counting Line', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Draw Counting Line', min(1280, width), min(720, height))
        cv2.setMouseCallback('Draw Counting Line', self.mouse_callback)

        # Add instructions to image
        instructions = [
            "INSTRUCTIONS:",
            "1. Click TWO points to draw the counting line",
            "2. The arrow shows the 'IN' direction",
            "3. Press 'r' to reset",
            "4. Press 's' to save and exit",
            "5. Press 'q' to quit without saving"
        ]

        y_offset = 30
        for i, text in enumerate(instructions):
            color = (0, 255, 255) if i == 0 else (255, 255, 255)
            thickness = 2 if i == 0 else 1
            cv2.putText(self.display_image, text, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)

        cv2.imshow('Draw Counting Line', self.display_image)

        print("\n" + "="*70)
        print("Interactive Line Drawing Tool")
        print("="*70)
        print("\nInstructions:")
        print("  1. Click TWO points on the image to define the counting line")
        print("  2. The arrow shows the 'IN' direction (left-to-right crossing)")
        print("  3. Press 'r' to reset and start over")
        print("  4. Press 's' to save and exit")
        print("  5. Press 'q' to quit without saving")
        print("\nFrame dimensions: {}x{}".format(width, height))
        print("="*70 + "\n")

        # Main loop
        while True:
            key = cv2.waitKey(1) & 0xFF

            if key == ord('r'):
                # Reset
                self.points = []
                self.display_image = self.image.copy()
                y_offset = 30
                for i, text in enumerate(instructions):
                    color = (0, 255, 255) if i == 0 else (255, 255, 255)
                    thickness = 2 if i == 0 else 1
                    cv2.putText(self.display_image, text, (10, y_offset + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)
                cv2.imshow('Draw Counting Line', self.display_image)
                print("\n[Reset] Click two points to draw line")

            elif key == ord('s'):
                # Save
                if len(self.points) == 2:
                    cv2.destroyAllWindows()
                    return self.points
                else:
                    print("\n[Warning] Please select 2 points before saving")

            elif key == ord('q'):
                # Quit
                cv2.destroyAllWindows()
                return None

        cv2.destroyAllWindows()
        return None


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Interactive tool to draw counting line on video',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python draw_line.py data/input/IMG_9741.MOV

  Then use the coordinates with main.py:
  python main.py data/input/IMG_9741.MOV --line-start X1 Y1 --line-end X2 Y2
        """
    )

    parser.add_argument('input', type=str,
                       help='Path to input video or image file')

    parser.add_argument('--output-config', type=str,
                       help='Save coordinates to a config file')

    args = parser.parse_args()

    # Check if input exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    # Draw line
    drawer = LineDrawer(args.input)
    points = drawer.draw_line()

    if points is None:
        print("\n[Cancelled] No line was saved")
        sys.exit(0)

    # Print results
    print("\n" + "="*70)
    print("Line Coordinates")
    print("="*70)
    print(f"Start Point: {points[0]}")
    print(f"End Point:   {points[1]}")
    print("="*70)
    print("\nUse these coordinates with main.py:\n")
    print(f"python3 main.py {args.input} --line-start {points[0][0]} {points[0][1]} --line-end {points[1][0]} {points[1][1]}")
    print("\nOr copy this command:\n")
    print(f"python3 main.py {args.input} \\")
    print(f"  --line-start {points[0][0]} {points[0][1]} \\")
    print(f"  --line-end {points[1][0]} {points[1][1]}")
    print("="*70 + "\n")

    # Save to config if requested
    if args.output_config:
        import yaml
        config_path = Path(args.output_config)

        # Load existing config or create new
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            config = {}

        # Update counting line
        if 'counting_line' not in config:
            config['counting_line'] = {}

        config['counting_line']['start_point'] = list(points[0])
        config['counting_line']['end_point'] = list(points[1])

        # Save config
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        print(f"[Saved] Line coordinates saved to: {config_path}\n")

    return 0


if __name__ == '__main__':
    sys.exit(main())
