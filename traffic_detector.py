import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Dict
import time


class TrafficDetector:
    """
    AI-powered traffic management assistant that detects people crossing the road.
    """
    
    def __init__(self, model_path: str = "yolov8n.pt"):
        """
        Initialize the traffic detector with YOLO model.
        
        Args:
            model_path: Path to YOLO model weights
        """
        self.model = YOLO(model_path)
        self.person_class_id = 0  # COCO dataset person class
        self.crossing_threshold = 0.5  # Confidence threshold for person detection
        self.previous_positions = {}  # Track person positions for crossing detection
        self.frame_count = 0
        
        # Define road area (you can adjust these coordinates based on your camera angle)
        self.road_area = None  # Will be set based on frame dimensions
        
    def set_road_area(self, frame_height: int, frame_width: int):
        """
        Set the road detection area. Adjust these coordinates based on your camera setup.
        
        Args:
            frame_height: Height of the video frame
            frame_width: Width of the video frame
        """
        # Define road area as bottom portion of frame (adjust as needed)
        road_y_start = int(frame_height * 0.4)  # Start road detection from 40% down
        road_y_end = frame_height  # End at bottom of frame
        
        self.road_area = {
            'y_start': road_y_start,
            'y_end': road_y_end,
            'x_start': 0,
            'x_end': frame_width
        }
    
    def detect_people(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect people in the frame using YOLO.
        
        Args:
            frame: Input video frame
            
        Returns:
            List of detected people with bounding boxes and confidence scores
        """
        results = self.model(frame, verbose=False)
        people = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Check if it's a person (class 0) with sufficient confidence
                    if int(box.cls[0]) == self.person_class_id and float(box.conf[0]) >= self.crossing_threshold:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])
                        
                        people.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': confidence,
                            'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                        })
        
        return people
    
    def is_in_road_area(self, person_center: List[int]) -> bool:
        """
        Check if a person is in the road area.
        
        Args:
            person_center: [x, y] coordinates of person's center
            
        Returns:
            True if person is in road area, False otherwise
        """
        if self.road_area is None:
            return True  # If no road area defined, consider all area as road
            
        x, y = person_center
        return (self.road_area['x_start'] <= x <= self.road_area['x_end'] and
                self.road_area['y_start'] <= y <= self.road_area['y_end'])
    
    def detect_crossing_movement(self, current_people: List[Dict]) -> List[Dict]:
        """
        Detect if people are crossing the road by tracking movement.
        
        Args:
            current_people: List of currently detected people
            
        Returns:
            List of people who are crossing the road
        """
        crossing_people = []
        
        for person in current_people:
            person_center = person['center']
            
            # Check if person is in road area
            if self.is_in_road_area(person_center):
                # Simple heuristic: if person is in road area, they're crossing
                # In a more sophisticated system, you'd track movement over time
                crossing_people.append(person)
        
        return crossing_people
    
    def generate_description(self, crossing_people: List[Dict]) -> str:
        """
        Generate human-readable description of people crossing the road.
        
        Args:
            crossing_people: List of people detected crossing the road
            
        Returns:
            Human-readable description string
        """
        count = len(crossing_people)
        
        if count == 0:
            return "No one is crossing the road."
        elif count == 1:
            return "A person is crossing the road."
        elif count == 2:
            return "Two people are crossing the road."
        elif count == 3:
            return "Three people are crossing the road."
        elif count <= 5:
            return f"{count} people are crossing the road."
        else:
            return "A group of people are crossing the road."
    
    def process_frame(self, frame: np.ndarray) -> str:
        """
        Process a single frame and return detection result.
        
        Args:
            frame: Input video frame
            
        Returns:
            Human-readable description of crossing detection
        """
        # Set road area on first frame
        if self.road_area is None:
            height, width = frame.shape[:2]
            self.set_road_area(height, width)
        
        # Detect people in frame
        people = self.detect_people(frame)
        
        # Detect who is crossing the road
        crossing_people = self.detect_crossing_movement(people)
        
        # Generate description
        description = self.generate_description(crossing_people)
        
        # Update frame count
        self.frame_count += 1
        
        return description
    
    def process_video_stream(self, video_source: str = 0, display: bool = True):
        """
        Process video stream in real-time.
        
        Args:
            video_source: Video source (0 for webcam, or path to video file)
            display: Whether to display the video with annotations
        """
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {video_source}")
            return
        
        print("Traffic Detection System Started")
        print("Press 'q' to quit, 'r' to reset road area")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video stream")
                break
            
            # Process frame
            description = self.process_frame(frame)
            
            # Display result
            print(f"Frame {self.frame_count}: {description}")
            
            if display:
                # Draw road area
                if self.road_area:
                    cv2.rectangle(frame, 
                                (self.road_area['x_start'], self.road_area['y_start']),
                                (self.road_area['x_end'], self.road_area['y_end']),
                                (0, 255, 0), 2)
                    cv2.putText(frame, "Road Area", 
                              (self.road_area['x_start'], self.road_area['y_start'] - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Draw detected people
                people = self.detect_people(frame)
                for person in people:
                    x1, y1, x2, y2 = person['bbox']
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(frame, f"Person: {person['confidence']:.2f}",
                              (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                
                # Display description on frame
                cv2.putText(frame, description, (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Show frame
                cv2.imshow('Traffic Detection', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.road_area = None  # Reset road area
                    print("Road area reset")
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    """
    Main function to run the traffic detection system.
    """
    # Initialize detector
    detector = TrafficDetector()
    
    # Choose video source
    # Use 0 for webcam, or provide path to video file
    video_source = 0  # Change to video file path if needed
    
    print("Starting Traffic Detection System...")
    print("Make sure you have a camera connected or provide a video file path.")
    
    try:
        detector.process_video_stream(video_source, display=True)
    except KeyboardInterrupt:
        print("\nSystem stopped by user")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have installed all dependencies: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
