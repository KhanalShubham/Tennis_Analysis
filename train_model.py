#!/usr/bin/env python
"""
Train YOLOv8 model for tennis ball detection.
Run this script directly with: python train_model.py
"""

from ultralytics import YOLO
from pathlib import Path

def main():
    # Define paths
    dataset_dir = Path(__file__).parent / "tennis-ball-detection-6"
    data_yaml = dataset_dir / "data.yaml"
    
    print(f"Dataset YAML: {data_yaml}")
    print(f"Exists: {data_yaml.exists()}")
    
    if not data_yaml.exists():
        print(f"❌ data.yaml not found at {data_yaml}")
        print("Make sure to download the dataset first using download_dataset.py")
        return
    
    # Load YOLOv8 model
    print("\n✅ Loading YOLOv8 Nano model...")
    model = YOLO('yolov8n.pt')
    
    # Train the model
    print("\n🚀 Starting training...")
    results = model.train(
        data=str(data_yaml),
        epochs=50,  # Full training
        imgsz=640,
        device=0,  # GPU if available
        patience=10,
        save=True,
        project="runs/detect",
        name="tennis_ball_detector",
        verbose=True
    )
    
    print("\n✅ Training complete!")
    print(f"Results saved to: {results.save_dir}")
    
    # Test the model
    print("\n🧪 Running validation...")
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50}")
    print(f"mAP50-95: {metrics.box.map}")

if __name__ == "__main__":
    main()
