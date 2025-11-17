#!/usr/bin/env python
"""
Download tennis ball detection dataset from Roboflow.
Run this script directly with: python download_dataset.py
"""

from roboflow import Roboflow
import os

# Change to script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

print("Initializing Roboflow...")
rf = Roboflow(api_key="dDk1CBY7JYmUVjqO8xWL")

print("Accessing project...")
project = rf.workspace("viren-dhanwani").project("tennis-ball-detection")

print("Getting version 6...")
version = project.version(6)

print("Downloading dataset...")
dataset = version.download("yolov5")

print("\n✅ Dataset downloaded successfully!")
print(f"📁 Dataset location: {dataset.location}")
