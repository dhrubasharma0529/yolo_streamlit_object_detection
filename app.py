import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
from PIL import Image
import tempfile
import time

st.title("YOLOv8 Object Detection")

# Load model
model = YOLO("yolov8n.pt")

option = st.radio("Select source:", ("Image", "Video Upload", "Webcam"))

# ---------------- IMAGE ----------------
if option == "Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        img_array = np.array(image)

        results = model.predict(source=img_array, save=False, imgsz=640, conf=0.25, device="cpu")

        # parse and draw boxes
        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            class_ids = result.boxes.cls

            for box, score, class_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = map(int, box)
                label = model.names[int(class_id)]
                confidence = float(score)

                cv2.rectangle(img_array, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img_array, f"{label} {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        st.image(img_array, channels="BGR", caption="Detection Result", use_container_width=True)

# ---------------- VIDEO ----------------
elif option == "Video Upload":
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        st.video(tfile.name)
        stframe = st.empty()

        if st.button("Run Detection"):
            cap = cv2.VideoCapture(tfile.name)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.predict(source=frame, save=False, imgsz=640, conf=0.25, device="cpu")
                for result in results:
                    boxes = result.boxes.xyxy
                    scores = result.boxes.conf
                    class_ids = result.boxes.cls

                    for box, score, class_id in zip(boxes, scores, class_ids):
                        x1, y1, x2, y2 = map(int, box)
                        label = model.names[int(class_id)]
                        confidence = float(score)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                stframe.image(frame, channels="BGR", use_container_width=True)
            cap.release()


elif option == "Webcam":
    run = st.checkbox("Start Webcam Detection")
    stframe = st.empty()
    cap = cv2.VideoCapture(0)

    while run:
        success, frame = cap.read()
        if not success:
            st.error("Failed to access webcam.")
            break

        results = model.predict(source=frame, save=False, imgsz=640, conf=0.25, device="cpu")
        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            class_ids = result.boxes.cls

            for box, score, class_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = map(int, box)
                label = model.names[int(class_id)]
                confidence = float(score)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        stframe.image(frame, channels="BGR", use_container_width=True)
        time.sleep(0.02)

    cap.release()
    st.success("Webcam stopped.")
