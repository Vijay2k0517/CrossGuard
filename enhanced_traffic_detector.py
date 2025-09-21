#!/usr/bin/env python3
"""
Enhanced Traffic Detection System with configuration support and advanced features.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Dict, Optional
import time
import logging
from config import (
    DETECTION_CONFIG, 
    ROAD_AREA_CONFIG, 
    OUTPUT_CONFIG, 
    VIDEO_CONFIG,
    PERFORMANCE_CONFIG,
    ADVANCED_CONFIG
)


class EnhancedTrafficDetector:
    """
    Enhanced AI-powered traffic management assistant with advanced features.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the enhanced traffic detector.
        
        Args:
            config: Optional configuration dictionary to override defaults
        """
        self.config = config or {}
        
        # Initialize logging
        self._setup_logging()
        
        # Load YOLO model
        model_path = self.config.get('model_path', DETECTION_CONFIG['model_path'])
        self.model = YOLO(model_path)
        
        # Detection settings
        self.confidence_threshold = self.config.get('confidence_threshold', DETECTION_CONFIG['confidence_threshold'])
        self.person_class_id = DETECTION_CONFIG['person_class_id']
        
        # Advanced settings
        self.track_movement = ADVANCED_CONFIG['track_movement']
        self.movement_threshold = ADVANCED_CONFIG['movement_threshold']
        self.min_person_size = ADVANCED_CONFIG['min_person_size']
        self.max_person_size = ADVANCED_CONFIG['max_person_size']
        
        # Tracking data
        self.person_tracks = {}  # Track person positions over time
        self.frame_count = 0
        self.last_frame_time = time.time()
        
        # Road area
        self.road_area = None
        self.road_area_type = 'default'
        
        self.logger.info("Enhanced Traffic Detector initialized")
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_level = getattr(logging, PERFORMANCE_CONFIG['log_level'])
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            filename=PERFORMANCE_CONFIG['log_file'] if PERFORMANCE_CONFIG['save_logs'] else None
        )
        self.logger = logging.getLogger(__name__)
    
    def set_road_area_type(self, area_type: str = 'default'):
        """
        Set the road area type based on predefined configurations.
        
        Args:
            area_type: Type of road area ('default', 'intersection', 'highway', 'sidewalk')
        """
        self.road_area_type = area_type
        self.road_area = None  # Will be recalculated on next frame
        self.logger.info(f"Road area type set to: {area_type}")
    
    def _calculate_road_area(self, frame_height: int, frame_width: int):
        """Calculate road area based on configuration."""
        if self.road_area_type == 'default':
            config = ROAD_AREA_CONFIG['default_road_area']
        elif self.road_area_type in ROAD_AREA_CONFIG['custom_areas']:
            config = ROAD_AREA_CONFIG['custom_areas'][self.road_area_type]
        else:
            config = ROAD_AREA_CONFIG['default_road_area']
        
        self.road_area = {
            'y_start': int(frame_height * config['y_start_percent']),
            'y_end': int(frame_height * config['y_end_percent']),
            'x_start': int(frame_width * config['x_start_percent']),
            'x_end': int(frame_width * config['x_end_percent'])
        }
        
        self.logger.debug(f"Road area calculated: {self.road_area}")
    
    def detect_people(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect people in the frame with enhanced filtering.
        
        Args:
            frame: Input video frame
            
        Returns:
            List of detected people with enhanced information
        """
        results = self.model(frame, verbose=False)
        people = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    if (int(box.cls[0]) == self.person_class_id and 
                        float(box.conf[0]) >= self.confidence_threshold):
                        
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])
                        
                        # Calculate person size
                        person_width = x2 - x1
                        person_height = y2 - y1
                        person_size = max(person_width, person_height)
                        
                        # Filter by size
                        if (self.min_person_size <= person_size <= self.max_person_size):
                            person_id = f"person_{len(people)}"
                            
                            people.append({
                                'id': person_id,
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': confidence,
                                'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)],
                                'size': person_size,
                                'timestamp': time.time()
                            })
        
        return people
    
    def update_person_tracks(self, current_people: List[Dict]):
        """Update person tracking information."""
        current_time = time.time()
        
        # Update existing tracks
        for person in current_people:
            person_id = person['id']
            current_pos = person['center']
            
            if person_id in self.person_tracks:
                # Calculate movement
                last_pos = self.person_tracks[person_id]['last_position']
                movement = np.sqrt((current_pos[0] - last_pos[0])**2 + (current_pos[1] - last_pos[1])**2)
                
                self.person_tracks[person_id].update({
                    'last_position': current_pos,
                    'last_seen': current_time,
                    'movement': movement,
                    'is_moving': movement > self.movement_threshold
                })
            else:
                # New track
                self.person_tracks[person_id] = {
                    'last_position': current_pos,
                    'last_seen': current_time,
                    'movement': 0,
                    'is_moving': False,
                    'first_seen': current_time
                }
        
        # Clean up old tracks
        timeout = 2.0  # Remove tracks older than 2 seconds
        old_tracks = [pid for pid, track in self.person_tracks.items() 
                     if current_time - track['last_seen'] > timeout]
        
        for pid in old_tracks:
            del self.person_tracks[pid]
    
    def is_in_road_area(self, person_center: List[int]) -> bool:
        """Check if a person is in the road area."""
        if self.road_area is None:
            return True
        
        x, y = person_center
        return (self.road_area['x_start'] <= x <= self.road_area['x_end'] and
                self.road_area['y_start'] <= y <= self.road_area['y_end'])
    
    def detect_crossing_people(self, current_people: List[Dict]) -> List[Dict]:
        """
        Detect people crossing the road with enhanced logic.
        
        Args:
            current_people: List of currently detected people
            
        Returns:
            List of people who are crossing the road
        """
        crossing_people = []
        
        for person in current_people:
            person_id = person['id']
            person_center = person['center']
            
            # Check if person is in road area
            if self.is_in_road_area(person_center):
                # Enhanced crossing detection
                is_crossing = True
                
                if self.track_movement and person_id in self.person_tracks:
                    track = self.person_tracks[person_id]
                    
                    # Consider movement-based crossing detection
                    if ADVANCED_CONFIG['crossing_detection_method'] == 'movement_based':
                        is_crossing = track['is_moving']
                    
                    # Filter out static detections if enabled
                    if ADVANCED_CONFIG['remove_static_detections'] and not track['is_moving']:
                        is_crossing = False
                
                if is_crossing:
                    crossing_people.append(person)
        
        return crossing_people
    
    def generate_enhanced_description(self, crossing_people: List[Dict]) -> str:
        """
        Generate enhanced human-readable description.
        
        Args:
            crossing_people: List of people detected crossing the road
            
        Returns:
            Enhanced description string
        """
        count = len(crossing_people)
        config = OUTPUT_CONFIG['descriptions']
        
        if count == 0:
            return config['no_crossing']
        elif count == 1:
            return config['single_person']
        elif count == 2:
            return config['two_people']
        elif count == 3:
            return config['three_people']
        elif count < config['group_threshold']:
            return config['few_people'].format(count=count)
        else:
            return config['many_people']
    
    def process_frame(self, frame: np.ndarray) -> str:
        """
        Process a single frame with enhanced features.
        
        Args:
            frame: Input video frame
            
        Returns:
            Human-readable description of crossing detection
        """
        # Calculate road area if not set
        if self.road_area is None:
            height, width = frame.shape[:2]
            self._calculate_road_area(height, width)
        
        # Detect people
        people = self.detect_people(frame)
        
        # Update tracking if enabled
        if self.track_movement:
            self.update_person_tracks(people)
        
        # Detect crossing people
        crossing_people = self.detect_crossing_people(people)
        
        # Generate description
        description = self.generate_enhanced_description(crossing_people)
        
        # Update frame count and timing
        self.frame_count += 1
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_frame_time) if self.last_frame_time else 0
        self.last_frame_time = current_time
        
        # Log performance metrics
        if self.frame_count % 30 == 0:  # Log every 30 frames
            self.logger.info(f"Frame {self.frame_count}: {description} (FPS: {fps:.1f})")
        
        return description
    
    def draw_enhanced_annotations(self, frame: np.ndarray, people: List[Dict], crossing_people: List[Dict]):
        """Draw enhanced annotations on the frame."""
        config = OUTPUT_CONFIG['display']
        
        # Draw road area
        if config['show_road_area'] and self.road_area:
            cv2.rectangle(frame, 
                        (self.road_area['x_start'], self.road_area['y_start']),
                        (self.road_area['x_end'], self.road_area['y_end']),
                        (0, 255, 0), config['bbox_thickness'])
            cv2.putText(frame, f"Road Area ({self.road_area_type})", 
                      (self.road_area['x_start'], self.road_area['y_start'] - 10),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), config['font_thickness'])
        
        # Draw person detections
        if config['show_detections']:
            for person in people:
                x1, y1, x2, y2 = person['bbox']
                person_id = person['id']
                
                # Color based on crossing status
                color = (0, 0, 255) if person in crossing_people else (255, 0, 0)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, config['bbox_thickness'])
                
                # Add person info
                info_text = f"Person: {person['confidence']:.2f}"
                if config['show_confidence']:
                    cv2.putText(frame, info_text,
                              (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                # Add movement info if tracking
                if self.track_movement and person_id in self.person_tracks:
                    track = self.person_tracks[person_id]
                    movement_text = f"Moving: {track['is_moving']}"
                    cv2.putText(frame, movement_text,
                              (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    def process_video_stream(self, video_source: str = 0, display: bool = True):
        """
        Process video stream with enhanced features.
        
        Args:
            video_source: Video source (0 for webcam, or path to video file)
            display: Whether to display the video with annotations
        """
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            self.logger.error(f"Could not open video source {video_source}")
            return
        
        # Set camera properties if using webcam
        if video_source == 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG['default_resolution'][0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG['default_resolution'][1])
        
        self.logger.info("Enhanced Traffic Detection System Started")
        print("Enhanced Traffic Detection System Started")
        print("Press 'q' to quit, 'r' to reset road area, 's' to change road area type")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    self.logger.info("End of video stream")
                    break
                
                # Process frame
                description = self.process_frame(frame)
                print(f"Frame {self.frame_count}: {description}")
                
                if display:
                    # Get current detections for visualization
                    people = self.detect_people(frame)
                    crossing_people = self.detect_crossing_people(people)
                    
                    # Draw annotations
                    self.draw_enhanced_annotations(frame, people, crossing_people)
                    
                    # Display description
                    cv2.putText(frame, description, (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, OUTPUT_CONFIG['display']['font_scale'], 
                              (0, 0, 255), OUTPUT_CONFIG['display']['font_thickness'])
                    
                    # Show frame
                    cv2.imshow('Enhanced Traffic Detection', frame)
                    
                    # Handle key presses
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('r'):
                        self.road_area = None
                        self.person_tracks.clear()
                        print("Road area and tracks reset")
                    elif key == ord('s'):
                        # Cycle through road area types
                        area_types = ['default', 'intersection', 'highway', 'sidewalk']
                        current_index = area_types.index(self.road_area_type)
                        next_index = (current_index + 1) % len(area_types)
                        self.set_road_area_type(area_types[next_index])
                        print(f"Road area type changed to: {self.road_area_type}")
        
        except KeyboardInterrupt:
            self.logger.info("System stopped by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.logger.info("Video processing completed")


def main():
    """Main function for enhanced traffic detection."""
    print("Enhanced Traffic Detection System")
    print("=================================")
    
    # You can override configuration here
    custom_config = {
        'confidence_threshold': 0.6,  # Higher confidence for stricter detection
    }
    
    detector = EnhancedTrafficDetector(config=custom_config)
    
    # Set road area type
    detector.set_road_area_type('default')  # Change to 'intersection', 'highway', or 'sidewalk'
    
    # Start processing
    video_source = 0  # Change to video file path if needed
    
    try:
        detector.process_video_stream(video_source, display=True)
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have installed all dependencies: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
