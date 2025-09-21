#!/usr/bin/env python3
"""
Test script for the Traffic Detection System.
This script tests the basic functionality without requiring a camera.
"""

import numpy as np
import cv2
from traffic_detector import TrafficDetector
from enhanced_traffic_detector import EnhancedTrafficDetector


def create_test_frame_with_person():
    """Create a synthetic test frame with a simple person representation."""
    # Create a black frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Add a simple "person" (rectangle) in the road area
    # This is a very basic representation - real detection will be much more sophisticated
    cv2.rectangle(frame, (300, 300), (350, 450), (255, 255, 255), -1)  # White rectangle as person
    
    # Add some background elements
    cv2.rectangle(frame, (0, 400), (640, 480), (100, 100, 100), -1)  # Road
    cv2.rectangle(frame, (0, 0), (640, 200), (0, 150, 0), -1)  # Sky/background
    
    return frame


def create_test_frame_empty():
    """Create a test frame with no people."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Add background elements only
    cv2.rectangle(frame, (0, 400), (640, 480), (100, 100, 100), -1)  # Road
    cv2.rectangle(frame, (0, 0), (640, 200), (0, 150, 0), -1)  # Sky/background
    
    return frame


def test_basic_detector():
    """Test the basic traffic detector."""
    print("=== Testing Basic Traffic Detector ===")
    
    detector = TrafficDetector()
    
    # Test with empty frame
    empty_frame = create_test_frame_empty()
    result = detector.process_frame(empty_frame)
    print(f"Empty frame result: {result}")
    
    # Test with frame containing person
    person_frame = create_test_frame_with_person()
    result = detector.process_frame(person_frame)
    print(f"Person frame result: {result}")
    
    print("Basic detector test completed\n")


def test_enhanced_detector():
    """Test the enhanced traffic detector."""
    print("=== Testing Enhanced Traffic Detector ===")
    
    detector = EnhancedTrafficDetector()
    
    # Test different road area types
    road_types = ['default', 'intersection', 'highway', 'sidewalk']
    
    for road_type in road_types:
        detector.set_road_area_type(road_type)
        
        # Test with empty frame
        empty_frame = create_test_frame_empty()
        result = detector.process_frame(empty_frame)
        print(f"{road_type} - Empty frame: {result}")
        
        # Test with person frame
        person_frame = create_test_frame_with_person()
        result = detector.process_frame(person_frame)
        print(f"{road_type} - Person frame: {result}")
    
    print("Enhanced detector test completed\n")


def test_configuration():
    """Test configuration loading."""
    print("=== Testing Configuration ===")
    
    try:
        from config import DETECTION_CONFIG, ROAD_AREA_CONFIG, OUTPUT_CONFIG
        
        print(f"Detection confidence threshold: {DETECTION_CONFIG['confidence_threshold']}")
        print(f"Default road area Y start: {ROAD_AREA_CONFIG['default_road_area']['y_start_percent']}")
        print(f"No crossing message: {OUTPUT_CONFIG['descriptions']['no_crossing']}")
        
        print("Configuration loaded successfully\n")
        
    except ImportError as e:
        print(f"Configuration test failed: {e}\n")


def test_dependencies():
    """Test if all required dependencies are available."""
    print("=== Testing Dependencies ===")
    
    dependencies = [
        ('cv2', 'OpenCV'),
        ('numpy', 'NumPy'),
        ('ultralytics', 'Ultralytics YOLO'),
        ('torch', 'PyTorch')
    ]
    
    for module_name, display_name in dependencies:
        try:
            __import__(module_name)
            print(f"✓ {display_name} - Available")
        except ImportError:
            print(f"✗ {display_name} - Missing")
    
    print("Dependency test completed\n")


def main():
    """Run all tests."""
    print("Traffic Detection System - Test Suite")
    print("=====================================")
    
    # Test dependencies first
    test_dependencies()
    
    # Test configuration
    test_configuration()
    
    # Test basic detector
    test_basic_detector()
    
    # Test enhanced detector
    test_enhanced_detector()
    
    print("All tests completed!")
    print("\nNote: These tests use synthetic frames.")
    print("For real testing, use a webcam or video file with actual people.")
    print("\nTo run with real video:")
    print("python traffic_detector.py")
    print("python enhanced_traffic_detector.py")


if __name__ == "__main__":
    main()
