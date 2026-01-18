# People Counter with YOLOv8

A robust OpenCV/Python application for counting people walking through a door from video files using YOLOv8 object detection and SORT tracking algorithm.

## Features

- **YOLOv8 Detection**: State-of-the-art person detection using Ultralytics YOLOv8
- **SORT Tracking**: Robust multi-object tracking with Kalman filtering
- **Bidirectional Counting**: Separate counts for people entering and exiting
- **Visual Output**: Annotated video with bounding boxes, track IDs, and real-time counts
- **Data Logging**: Export crossing events and statistics to CSV/JSON
- **Configurable**: YAML-based configuration for easy customization
- **GPU Acceleration**: Automatic GPU detection and usage when available

## Project Structure

```
Intelligent_Systems/
├── people_counter/           # Main package
│   ├── core/                 # Core functionality
│   │   ├── detector.py       # YOLOv8 detection
│   │   ├── counter.py        # Line crossing logic
│   │   └── video_processor.py # Main pipeline
│   ├── tracking/             # Tracking algorithms
│   │   ├── sort.py           # SORT tracker
│   │   ├── kalman_filter.py  # Kalman filter
│   │   └── track.py          # Track data structure
│   └── utils/                # Utilities
│       ├── geometry.py       # Geometric calculations
│       ├── visualization.py  # Drawing functions
│       ├── logger.py         # Data logging
│       └── config_manager.py # Configuration
├── configs/                  # Configuration files
│   └── default_config.yaml
├── data/
│   ├── input/                # Input videos
│   ├── output/               # Processed videos
│   └── logs/                 # CSV/JSON logs
├── main.py                   # CLI entry point
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- (Optional) CUDA-compatible GPU for faster processing

### Step 1: Clone or Navigate to Repository

```bash
cd /Users/lawrencetulod/School/Intelligent_Systems
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate  # On Windows
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- ultralytics (YOLOv8)
- opencv-python
- numpy
- torch & torchvision
- scipy (Hungarian algorithm)
- filterpy (Kalman filter)
- pandas (data logging)
- pyyaml (configuration)
- and other dependencies

### Step 4: Verify Installation

```bash
python main.py --help
```

## Quick Start

### Basic Usage

Process a video with default settings:

```bash
python main.py data/input/your_video.mp4
```

The processed video will be saved to `data/output/processed.mp4` by default.

### Specify Output Path

```bash
python main.py data/input/video.mp4 -o data/output/result.mp4
```

### Custom Counting Line

```bash
python main.py data/input/video.mp4 --line-start 150 400 --line-end 800 400
```

Coordinates are in pixels (x, y) where (0,0) is the top-left corner.

### Use Different YOLOv8 Model

```bash
# Faster, less accurate
python main.py data/input/video.mp4 --model yolov8n

# Balanced (default)
python main.py data/input/video.mp4 --model yolov8s

# More accurate, slower
python main.py data/input/video.mp4 --model yolov8m
```

Available models: `yolov8n`, `yolov8s`, `yolov8m`, `yolov8l`, `yolov8x`

### Adjust Detection Confidence

```bash
python main.py data/input/video.mp4 --confidence 0.6
```

Higher confidence = fewer false positives, but may miss some people.

## Configuration

### Using Configuration Files

The application uses YAML configuration files for detailed settings:

```bash
python main.py data/input/video.mp4 -c configs/my_config.yaml
```

### Configuration Options

Edit `configs/default_config.yaml` to customize:

**Detection Settings:**
```yaml
detection:
  model: "yolov8s"              # Model variant
  confidence_threshold: 0.5      # Detection confidence
  device: "auto"                 # auto, cpu, cuda
```

**Tracking Settings:**
```yaml
tracking:
  max_age: 30                    # Max frames without detection
  min_hits: 3                    # Min detections before confirmed
  iou_threshold: 0.3             # IoU for matching
```

**Counting Line:**
```yaml
counting_line:
  start_point: [100, 300]        # Line start (x, y)
  end_point: [700, 300]          # Line end (x, y)
  cooldown_frames: 30            # Anti-jitter cooldown
  min_distance_threshold: 50     # Distance to reset state
```

**Visualization:**
```yaml
visualization:
  show_bounding_boxes: true
  show_track_ids: true
  show_counting_line: true
  show_trajectory: true
```

**Logging:**
```yaml
logging:
  enabled: true
  formats: ["csv", "json"]       # Output formats
  output_dir: "data/logs"
```

## Output

### Processed Video

The output video includes:
- Green bounding boxes around detected people
- Track IDs above each person
- Blue counting line with directional arrow
- Cyan trajectory trails
- Real-time count overlay (IN/OUT/NET)
- FPS and frame number

### Log Files

When processing completes, logs are saved to `data/logs/`:

**CSV Files:**
- `{session}_crossing_events.csv`: All line crossing events
- `{session}_frame_statistics.csv`: Per-frame statistics
- `{session}_summary.csv`: Overall summary

**JSON File:**
- `{session}_session.json`: Complete session data including configuration

### Log File Contents

**Crossing Events CSV:**
```csv
timestamp,frame_number,track_id,direction,position
2025-12-02 14:23:15.234,450,7,in,"640.5,380.2"
2025-12-02 14:23:18.102,542,12,out,"655.1,385.7"
```

**Summary CSV:**
```csv
metric,value
total_in,42
total_out,38
net_count,4
total_crossings,80
unique_tracks,67
processing_time_seconds,182.3
average_fps,29.7
```

## How It Works

### 1. Detection (YOLOv8)

The system uses YOLOv8 to detect people in each frame. YOLOv8 is a state-of-the-art object detection model that can identify multiple people simultaneously with high accuracy.

### 2. Tracking (SORT Algorithm)

Detections are tracked across frames using the SORT (Simple Online and Realtime Tracking) algorithm:
- **Kalman Filter**: Predicts object position in next frame
- **Hungarian Algorithm**: Optimally assigns detections to existing tracks
- **IoU Matching**: Uses Intersection over Union for association

Each person gets a unique track ID that persists across frames.

### 3. Line Crossing Detection

The counter checks if tracked trajectories cross the counting line:
- Uses line-segment intersection algorithm
- Cross product determines direction (entering vs exiting)
- Anti-jitter mechanism prevents double-counting

### 4. Bidirectional Counting

- **IN**: People crossing from one side to the other
- **OUT**: People crossing in the opposite direction
- **NET**: Difference between IN and OUT (current occupancy)

## Performance Tips

### For Real-Time Processing

1. Use `yolov8n` (nano) model for speed
2. Reduce video resolution:
   ```yaml
   video:
     resize_width: 640  # Process at lower resolution
   ```
3. Enable frame skipping:
   ```yaml
   video:
     frame_skip: 2  # Process every 2nd frame
   ```

### For Maximum Accuracy

1. Use `yolov8m` or `yolov8l` model
2. Lower confidence threshold:
   ```yaml
   detection:
     confidence_threshold: 0.3
   ```
3. Increase tracking patience:
   ```yaml
   tracking:
     max_age: 50
     min_hits: 5
   ```

### GPU Acceleration

If you have a CUDA-compatible GPU:

1. Install CUDA toolkit from NVIDIA
2. Install PyTorch with CUDA support:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```
3. Set device in config:
   ```yaml
   detection:
     device: "cuda"  # or "cuda:0" for specific GPU
   ```

Expected speedup: 5-10x faster than CPU

## Troubleshooting

### Issue: YOLOv8 model download fails

**Solution**: Manually download model weights:
```bash
mkdir -p models
cd models
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

### Issue: Video output is corrupted

**Solution**: Try a different codec:
```yaml
video:
  output_codec: "MJPG"  # or "XVID", "avc1"
```

### Issue: Poor tracking in crowded scenes

**Solution**: Adjust tracking parameters:
```yaml
tracking:
  iou_threshold: 0.2  # Lower = more lenient matching
  max_age: 50         # Keep tracks longer
```

### Issue: People counted multiple times

**Solution**: Increase cooldown period:
```yaml
counting_line:
  cooldown_frames: 60  # Longer cooldown
  min_distance_threshold: 100  # Larger reset distance
```

### Issue: Out of memory error

**Solution**: Reduce batch size or resolution:
```yaml
video:
  resize_width: 640
performance:
  batch_size: 1
```

## Advanced Usage

### Setting Counting Line Interactively

To determine the best counting line coordinates:

1. Open your video in a video player (VLC, QuickTime, etc.)
2. Pause at a representative frame
3. Note the pixel coordinates where you want the line
4. Use these coordinates with `--line-start` and `--line-end`

Tip: Most video players show cursor coordinates in the bottom status bar.

### Processing Multiple Videos

Create a script to batch process:

```python
import glob
from people_counter.utils.config_manager import ConfigManager
from people_counter.core.video_processor import VideoProcessor

config = ConfigManager()
processor = VideoProcessor(config)

for video_path in glob.glob('data/input/*.mp4'):
    output_path = f"data/output/{Path(video_path).stem}_processed.mp4"
    processor.process_video(video_path, output_path)
    processor.reset()  # Reset between videos
```

### Custom Counting Logic

Extend the `PeopleCounter` class to implement custom counting logic:

```python
from people_counter.core.counter import PeopleCounter

class MyCustomCounter(PeopleCounter):
    def _check_crossing(self, track):
        # Your custom logic here
        super()._check_crossing(track)
        # Additional processing
```

## Algorithm Details

### Line-Segment Intersection

The system uses parametric line equations to detect when a person's trajectory crosses the counting line:

```
For segments P1→P2 (trajectory) and P3→P4 (counting line):
Intersection occurs when both segments cross each other
Direction is determined by the cross product of vectors
```

### Kalman Filter State

Each track maintains a state vector:
```
[x, y, s, r, vx, vy, vs]
where:
  x, y = center coordinates
  s = scale (bounding box area)
  r = aspect ratio
  vx, vy, vs = velocities
```

The filter predicts future positions based on constant velocity assumption.

## System Requirements

### Minimum Requirements
- CPU: Dual-core processor
- RAM: 4GB
- Storage: 500MB (for models and dependencies)
- OS: macOS, Linux, or Windows

### Recommended Requirements
- CPU: Quad-core processor
- RAM: 8GB
- GPU: NVIDIA GPU with 4GB VRAM (CUDA-compatible)
- Storage: 1GB

## License

This project is for educational purposes. YOLOv8 is licensed under AGPL-3.0.

## Acknowledgments

- **Ultralytics YOLOv8**: https://github.com/ultralytics/ultralytics
- **SORT Algorithm**: https://github.com/abewley/sort
- **FilterPy**: Kalman filter implementation

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review the configuration file comments
3. Ensure all dependencies are correctly installed

## Future Enhancements

Potential improvements for this system:
- [ ] GUI application with real-time preview
- [ ] Webcam/IP camera support
- [ ] Multi-line counting (multiple entry/exit points)
- [ ] Heat map visualization
- [ ] Real-time alerts when count exceeds threshold
- [ ] DeepSORT for appearance-based tracking
- [ ] Social distancing violation detection

---

Built with YOLOv8, OpenCV, and Python for the Intelligent Systems course.
