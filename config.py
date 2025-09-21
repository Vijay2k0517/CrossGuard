"""
Configuration file for the Traffic Detection System.
Modify these settings to customize the behavior of the system.
"""

# Detection Settings
DETECTION_CONFIG = {
    # YOLO model settings
    'model_path': 'yolov8n.pt',  # Path to YOLO model weights
    'confidence_threshold': 0.5,  # Minimum confidence for person detection
    'person_class_id': 0,         # COCO dataset person class ID
    
    # Processing settings
    'frame_skip': 1,              # Process every N frames (1 = every frame)
    'max_fps': 30,                # Maximum processing FPS
}

# Road Area Configuration
ROAD_AREA_CONFIG = {
    # Default road area (as percentage of frame dimensions)
    'default_road_area': {
        'y_start_percent': 0.4,   # Start road detection from 40% down
        'y_end_percent': 1.0,     # End at bottom of frame
        'x_start_percent': 0.0,   # Start from left edge
        'x_end_percent': 1.0,     # End at right edge
    },
    
    # Custom road areas for different scenarios
    'custom_areas': {
        'intersection': {
            'y_start_percent': 0.3,
            'y_end_percent': 0.8,
            'x_start_percent': 0.1,
            'x_end_percent': 0.9,
        },
        'highway': {
            'y_start_percent': 0.5,
            'y_end_percent': 0.95,
            'x_start_percent': 0.0,
            'x_end_percent': 1.0,
        },
        'sidewalk': {
            'y_start_percent': 0.2,
            'y_end_percent': 0.6,
            'x_start_percent': 0.2,
            'x_end_percent': 0.8,
        }
    }
}

# Output Settings
OUTPUT_CONFIG = {
    # Description templates
    'descriptions': {
        'no_crossing': "No one is crossing the road.",
        'single_person': "A person is crossing the road.",
        'two_people': "Two people are crossing the road.",
        'three_people': "Three people are crossing the road.",
        'few_people': "{count} people are crossing the road.",
        'many_people': "A group of people are crossing the road.",
        'group_threshold': 5,  # Number of people to consider as "group"
    },
    
    # Display settings
    'display': {
        'show_road_area': True,
        'show_detections': True,
        'show_confidence': True,
        'font_scale': 1.0,
        'font_thickness': 2,
        'bbox_thickness': 2,
    }
}

# Video Source Settings
VIDEO_CONFIG = {
    # Default video sources
    'default_webcam': 0,
    'default_resolution': (640, 480),
    
    # Supported video formats
    'supported_formats': ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'],
    
    # Camera settings
    'camera_settings': {
        'brightness': 50,
        'contrast': 50,
        'saturation': 50,
    }
}

# Performance Settings
PERFORMANCE_CONFIG = {
    # Processing optimization
    'use_gpu': True,              # Use GPU if available
    'batch_size': 1,              # Number of frames to process at once
    'max_queue_size': 10,         # Maximum frame queue size
    
    # Memory management
    'clear_cache_frequency': 100, # Clear cache every N frames
    'max_memory_usage': '2GB',    # Maximum memory usage
    
    # Logging
    'log_level': 'INFO',          # Logging level (DEBUG, INFO, WARNING, ERROR)
    'save_logs': True,            # Save logs to file
    'log_file': 'traffic_detection.log',
}

# Advanced Detection Settings
ADVANCED_CONFIG = {
    # Movement tracking
    'track_movement': True,       # Track person movement over time
    'movement_threshold': 10,     # Minimum pixel movement to consider
    'track_history_length': 10,   # Number of frames to keep in tracking history
    
    # Crossing detection
    'crossing_detection_method': 'area_based',  # 'area_based' or 'movement_based'
    'min_crossing_time': 0.5,     # Minimum time (seconds) to confirm crossing
    
    # Filtering
    'min_person_size': 30,        # Minimum person bounding box size
    'max_person_size': 500,       # Maximum person bounding box size
    'remove_static_detections': True,  # Remove detections that don't move
}