# Quick Start Guide

Get started with the People Counter in 5 minutes!

## Step 1: Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

This will download and install all required packages including YOLOv8, OpenCV, PyTorch, and other dependencies.

## Step 2: Verify Installation

```bash
# Run setup check
python setup_check.py
```

This will verify that everything is installed correctly and your system is ready.

## Step 3: Prepare Your Video

Place your video file in the `data/input/` directory:

```bash
cp /path/to/your/video.mp4 data/input/
```

## Step 4: Run People Counter

```bash
# Basic usage
python main.py data/input/your_video.mp4
```

That's it! The processed video will be saved to `data/output/processed.mp4`.

## Step 5: View Results

**Processed Video:**
- Location: `data/output/processed.mp4`
- Contains: Bounding boxes, track IDs, counting line, and real-time counts

**Log Files:**
- Location: `data/logs/`
- Contains: CSV and JSON files with crossing events and statistics

## Common Commands

### Process with custom output location
```bash
python main.py data/input/video.mp4 -o data/output/result.mp4
```

### Use faster model (for real-time performance)
```bash
python main.py data/input/video.mp4 --model yolov8n
```

### Set custom counting line
```bash
python main.py data/input/video.mp4 --line-start 200 400 --line-end 800 400
```

### Adjust detection sensitivity
```bash
# More sensitive (may have false positives)
python main.py data/input/video.mp4 --confidence 0.3

# Less sensitive (fewer false positives, may miss some people)
python main.py data/input/video.mp4 --confidence 0.7
```

## Tips for Best Results

### 1. Choose the Right Model

- **yolov8n**: Fastest, use for real-time or low-end hardware
- **yolov8s**: Balanced (recommended for most cases)
- **yolov8m**: More accurate, requires more processing power
- **yolov8l/x**: Highest accuracy, GPU recommended

### 2. Set Counting Line Properly

The counting line should be:
- Perpendicular to the flow of people
- In a well-lit area of the frame
- Away from edges where people might be partially visible

To find coordinates:
1. Open your video in a video player
2. Pause at a representative frame
3. Note the pixel coordinates (most players show this)
4. Use these with `--line-start` and `--line-end`

### 3. Adjust for Your Environment

**Indoor, well-lit:**
```bash
python main.py video.mp4 --model yolov8s --confidence 0.5
```

**Outdoor, varying light:**
```bash
python main.py video.mp4 --model yolov8m --confidence 0.4
```

**Crowded scenes:**
```bash
python main.py video.mp4 --model yolov8m --confidence 0.3
```

## Troubleshooting

### Problem: "Command not found: python"
**Solution:** Try `python3` instead:
```bash
python3 main.py data/input/video.mp4
```

### Problem: "No module named 'ultralytics'"
**Solution:** Install dependencies:
```bash
pip install -r requirements.txt
# or
pip3 install -r requirements.txt
```

### Problem: "Video output is black or corrupted"
**Solution:** Try a different codec:
```bash
# Edit configs/default_config.yaml
video:
  output_codec: "MJPG"  # instead of "mp4v"
```

### Problem: Processing is very slow
**Solutions:**
1. Use smaller model: `--model yolov8n`
2. Reduce resolution in `configs/default_config.yaml`:
   ```yaml
   video:
     resize_width: 640
   ```
3. Skip frames:
   ```yaml
   video:
     frame_skip: 2  # Process every other frame
   ```

### Problem: People are counted multiple times
**Solution:** Increase cooldown in `configs/default_config.yaml`:
```yaml
counting_line:
  cooldown_frames: 60  # Increase from default 30
```

## Next Steps

Once you're comfortable with basic usage:

1. **Customize Configuration**: Edit `configs/default_config.yaml` for fine-tuning
2. **Batch Processing**: Create scripts to process multiple videos
3. **Analyze Logs**: Use the CSV/JSON logs for detailed analysis
4. **Explore Examples**: Check `examples/basic_counting.py` for programmatic usage

For detailed information, see the full [README.md](README.md).

## Need Help?

- Check the [README.md](README.md) for comprehensive documentation
- Review the Troubleshooting section
- Ensure all dependencies are correctly installed with `python setup_check.py`

---

Happy counting! 🎯
