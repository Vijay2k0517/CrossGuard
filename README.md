# AI-Powered Traffic Management System

An intelligent traffic management assistant that analyzes video camera feeds in real-time to detect people crossing the road and generates human-readable descriptions.

## Features

- **Real-time Person Detection**: Uses YOLOv8 for accurate person detection
- **Road Crossing Analysis**: Detects when people are crossing designated road areas
- **Human-readable Output**: Generates clear, concise descriptions of crossing activity
- **Flexible Video Sources**: Works with webcams, video files, or IP cameras
- **Configurable Road Areas**: Customizable detection zones based on camera angle

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the traffic detection system with your default webcam:

```bash
python traffic_detector.py
```

### Using a Video File

```python
from traffic_detector import TrafficDetector

detector = TrafficDetector()
detector.process_video_stream("path/to/your/video.mp4", display=True)
```

### Using as a Module

```python
from traffic_detector import TrafficDetector
import cv2

# Initialize detector
detector = TrafficDetector()

# Process a single frame
cap = cv2.VideoCapture(0)
ret, frame = cap.read()

if ret:
    description = detector.process_frame(frame)
    print(description)
```

## Output Examples

The system generates short, clear descriptions:

- `"No one is crossing the road."` - When no people are detected in the road area
- `"A person is crossing the road."` - When one person is detected
- `"Two people are crossing the road."` - When two people are detected
- `"Three people are crossing the road."` - When three people are detected
- `"A group of people are crossing the road."` - When more than 5 people are detected

## Configuration

### Road Area Setup

The system automatically sets a default road area (bottom 60% of the frame). You can customize this by modifying the `set_road_area` method or adjusting these parameters:

```python
detector = TrafficDetector()

# Custom road area (adjust based on your camera setup)
def set_custom_road_area(frame_height, frame_width):
    # Example: Road area from 50% to 90% of frame height
    detector.road_area = {
        'y_start': int(frame_height * 0.5),
        'y_end': int(frame_height * 0.9),
        'x_start': 0,
        'x_end': frame_width
    }
```

### Detection Threshold

Adjust the confidence threshold for person detection:

```python
detector = TrafficDetector()
detector.crossing_threshold = 0.6  # Increase for stricter detection
```

## Controls

When running with display enabled:
- **'q'**: Quit the application
- **'r'**: Reset road area detection

## System Requirements

- Python 3.7+
- Webcam or video file input
- CUDA-compatible GPU (optional, for faster processing)

## Dependencies

- `opencv-python`: Computer vision library for video processing
- `ultralytics`: YOLOv8 implementation for object detection
- `numpy`: Numerical computing
- `torch`: PyTorch for deep learning models
- `Pillow`: Image processing

## Troubleshooting

### Common Issues

1. **Camera not detected**: Make sure your webcam is connected and not being used by another application
2. **Slow performance**: Consider using a GPU-enabled PyTorch installation or reducing video resolution
3. **Incorrect road detection**: Adjust the road area coordinates based on your camera angle

### Performance Tips

- Use a dedicated GPU for faster processing
- Reduce video resolution for better performance on slower systems
- Adjust the confidence threshold to balance accuracy and speed

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.
