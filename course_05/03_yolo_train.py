from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # start from pretrained weights, not from zero

# coco8.yaml = a tiny 8-image dataset that downloads automatically, good for a test.
# For your own data, write a yaml like my_data.yaml and use data="my_data.yaml".
model.train(data="coco8.yaml", epochs=20, imgsz=640, batch=8)

metrics = model.val()
print("mAP50:", metrics.box.map50)       # accuracy at IoU 0.5
print("mAP50-95:", metrics.box.map)      # average over IoU 0.5 ... 0.95

# Use the trained model
results = model("https://ultralytics.com/images/bus.jpg")
results[0].save("after_training.jpg")

# Export for deployment (phones, browsers, edge devices)
model.export(format="onnx")
