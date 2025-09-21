#!/usr/bin/env python3
"""
Example usage of the Traffic Detection System.
This file demonstrates different ways to use the traffic detector.
"""

import cv2
import time
from traffic_detector import TrafficDetector


def example_webcam_detection():
    """Example: Real-time detection using webcam"""
    print("=== Webcam Detection Example ===")
    
    detector = TrafficDetector()
    
    print("Starting webcam detection...")
    print("Press 'q' to quit, 'r' to reset road area")
    
    try:
        detector.process_video_stream(video_source=0, display=True)
    except Exception as e:
        print(f"Error with webcam: {e}")
        print("Make sure your webcam is connected and not in use by another application")


def example_video_file_detection():
    """Example: Detection using a video file"""
    print("=== Video File Detection Example ===")
    
    detector = TrafficDetector()
    video_path = "sample_video.mp4"  # Replace with your video file path
    
    print(f"Processing video file: {video_path}")
    
    try:
        detector.process_video_stream(video_source=video_path, display=True)
    except Exception as e:
        print(f"Error processing video: {e}")
        print("Make sure the video file exists and is in a supported format")


def example_single_frame_processing():
    """Example: Processing a single frame"""
    print("=== Single Frame Processing Example ===")
    
    detector = TrafficDetector()
    
    # Capture a single frame from webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Could not open webcam")
        return
    
    print("Capturing frame in 3 seconds...")
    time.sleep(3)
    
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        # Process the frame
        description = detector.process_frame(frame)
        print(f"Detection result: {description}")
        
        # Save the processed frame
        cv2.imwrite("captured_frame.jpg", frame)
        print("Frame saved as 'captured_frame.jpg'")
    else:
        print("Failed to capture frame")


def example_batch_processing():
    """Example: Processing multiple frames without display"""
    print("=== Batch Processing Example ===")
    
    detector = TrafficDetector()
    
    # Open video source
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Could not open webcam")
        return
    
    print("Processing 10 frames...")
    
    for i in range(10):
        ret, frame = cap.read()
        
        if not ret:
            print("End of video stream")
            break
        
        # Process frame without display
        description = detector.process_frame(frame)
        print(f"Frame {i+1}: {description}")
        
        time.sleep(0.5)  # Small delay between frames
    
    cap.release()
    print("Batch processing completed")


def example_custom_configuration():
    """Example: Using custom configuration"""
    print("=== Custom Configuration Example ===")
    
    # Create detector with custom settings
    detector = TrafficDetector()
    
    # Custom confidence threshold
    detector.crossing_threshold = 0.7  # Higher threshold for stricter detection
    
    print(f"Using custom confidence threshold: {detector.crossing_threshold}")
    
    # Custom road area (will be set when first frame is processed)
    def custom_road_setup(frame_height, frame_width):
        detector.road_area = {
            'y_start': int(frame_height * 0.3),  # Start from 30% down
            'y_end': int(frame_height * 0.8),    # End at 80% down
            'x_start': int(frame_width * 0.1),   # Start from 10% from left
            'x_end': int(frame_width * 0.9)      # End at 90% from left
        }
    
    # Process a few frames to demonstrate
    cap = cv2.VideoCapture(0)
    
    if cap.isOpened():
        for i in range(5):
            ret, frame = cap.read()
            if ret:
                description = detector.process_frame(frame)
                print(f"Frame {i+1}: {description}")
            time.sleep(1)
        cap.release()


def main():
    """Main function to run examples"""
    print("Traffic Detection System - Examples")
    print("====================================")
    
    while True:
        print("\nChoose an example to run:")
        print("1. Webcam Detection (Real-time)")
        print("2. Video File Detection")
        print("3. Single Frame Processing")
        print("4. Batch Processing")
        print("5. Custom Configuration")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            example_webcam_detection()
        elif choice == '2':
            example_video_file_detection()
        elif choice == '3':
            example_single_frame_processing()
        elif choice == '4':
            example_batch_processing()
        elif choice == '5':
            example_custom_configuration()
        elif choice == '6':
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
