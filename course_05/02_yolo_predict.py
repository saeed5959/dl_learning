from ultralytics import YOLO

model = YOLO("yolo26s.pt")

results = model("./bus.jpg")
r = results[0]
for box in r.boxes:
    name = model.names[int(box.cls)]
    print(f"{name:10s} confidence={float(box.conf):.2f} box={box.xyxy[0].tolist()}")
r.save("bus_result.jpg")
