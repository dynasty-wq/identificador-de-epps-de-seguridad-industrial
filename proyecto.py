import cv2
from ultralytics import YOLO

video_source = 'video_de_entrada.mp4' 
video_output = 'video_procesado_final.mp4'

model_url = "https://huggingface.co/Hansung-Cho/yolov8-ppe-detection/resolve/main/best.pt"
model = YOLO(model_url)
class_names = model.names

cap = cv2.VideoCapture(video_source)
if not cap.isOpened():
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

out = cv2.VideoWriter(video_output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break 

    results = model.predict(frame, conf=0.4, verbose=False)
    alerta_activa = False

    if results[0].boxes:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf)
            cls = int(box.cls)
            label_name = class_names[cls]

            if "no-" in label_name.lower() or "no " in label_name.lower():
                box_color = (0, 0, 255)
                if "hardhat" in label_name.lower() or "helmet" in label_name.lower():
                    alerta_activa = True
                text_label = f"! {label_name.upper()}"
            elif "hardhat" in label_name.lower() or "helmet" in label_name.lower():
                box_color = (0, 255, 0)
                text_label = "CASCO"
            elif "vest" in label_name.lower():
                box_color = (255, 0, 0)
                text_label = "CHALECO"
            else:
                box_color = (255, 255, 255)
                text_label = label_name.upper()

            text_label += f" {int(conf * 100)}%"

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

            font_scale = 0.7
            font_thickness = 2
            
            (text_width, text_height), _ = cv2.getTextSize(text_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            cv2.rectangle(frame, (x1, y1 - text_height - 12), (x1 + text_width + 6, y1), box_color, -1)
            cv2.putText(frame, text_label, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

    if alerta_activa:
        cv2.rectangle(frame, (0, 0), (frame_width, 50), (0, 0, 255), -1)
        cv2.putText(frame, "! ALERTA: TRABAJADOR SIN CASCO EN AREA DE RIESGO", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    out.write(frame)

cap.release()
out.release()
cv2.destroyAllWindows()