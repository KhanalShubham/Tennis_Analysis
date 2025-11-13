from ultralytics import YOLO

model= YOLO('yolov8x')

model.predict('inputs/shubham.jpg', save=True)