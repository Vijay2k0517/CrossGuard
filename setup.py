#!/usr/bin/env python3
"""
Setup script for the Traffic Detection System.
This script helps with initial setup and installation.
"""

import subprocess
import sys
import os
import platform


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} - Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} - Failed")
        print(f"Error: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print(f"✗ Python version {version.major}.{version.minor} is not supported")
        print("Please use Python 3.7 or higher")
        return False
    
    print(f"✓ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def install_dependencies():
    """Install required dependencies."""
    print("\n=== Installing Dependencies ===")
    
    # Upgrade pip first
    if not run_command(f"{sys.executable} -m pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt", "Installing requirements"):
        return False
    
    return True


def download_yolo_model():
    """Download YOLO model if not present."""
    print("\n=== Checking YOLO Model ===")
    
    model_path = "yolov8n.pt"
    if os.path.exists(model_path):
        print(f"✓ YOLO model already exists: {model_path}")
        return True
    
    print("Downloading YOLO model...")
    try:
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')  # This will download the model
        print("✓ YOLO model downloaded successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to download YOLO model: {e}")
        return False


def create_directories():
    """Create necessary directories."""
    print("\n=== Creating Directories ===")
    
    directories = ['logs', 'output', 'test_videos']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created directory: {directory}")
        else:
            print(f"✓ Directory already exists: {directory}")
    
    return True


def test_installation():
    """Test if the installation works."""
    print("\n=== Testing Installation ===")
    
    try:
        # Test imports
        import cv2
        import numpy as np
        from ultralytics import YOLO
        import torch
        
        print("✓ All imports successful")
        
        # Test YOLO model loading
        model = YOLO('yolov8n.pt')
        print("✓ YOLO model loaded successfully")
        
        # Test basic detector
        from traffic_detector import TrafficDetector
        detector = TrafficDetector()
        print("✓ Traffic detector initialized successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Installation test failed: {e}")
        return False


def print_usage_instructions():
    """Print usage instructions."""
    print("\n=== Usage Instructions ===")
    print("Your Traffic Detection System is ready!")
    print("\nBasic usage:")
    print("  python traffic_detector.py")
    print("\nEnhanced version:")
    print("  python enhanced_traffic_detector.py")
    print("\nRun examples:")
    print("  python example_usage.py")
    print("\nTest the system:")
    print("  python test_system.py")
    print("\nFor webcam usage:")
    print("  1. Connect your webcam")
    print("  2. Run the detector")
    print("  3. Press 'q' to quit")
    print("\nFor video file usage:")
    print("  1. Place your video file in the project directory")
    print("  2. Modify the video_source variable in the script")
    print("  3. Run the detector")


def main():
    """Main setup function."""
    print("Traffic Detection System - Setup")
    print("================================")
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create directories
    if not create_directories():
        return False
    
    # Install dependencies
    if not install_dependencies():
        print("\n⚠️  Some dependencies failed to install.")
        print("You may need to install them manually:")
        print("  pip install -r requirements.txt")
        return False
    
    # Download YOLO model
    if not download_yolo_model():
        print("\n⚠️  YOLO model download failed.")
        print("The model will be downloaded automatically on first use.")
    
    # Test installation
    if not test_installation():
        print("\n⚠️  Installation test failed.")
        print("Please check the error messages above.")
        return False
    
    # Print usage instructions
    print_usage_instructions()
    
    print("\n✓ Setup completed successfully!")
    return True


if __name__ == "__main__":
    success = main()
    if not success:
        print("\n✗ Setup failed. Please check the error messages above.")
        sys.exit(1)
