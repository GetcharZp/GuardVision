from ultralytics import YOLO

model = YOLO('runs/detect/train3/weights/best.pt')

success = model.export(format='onnx')

if success:
    print("Export successful!")
else:
    print("Export failed.")
