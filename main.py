from ultralytics import YOLO
import cv2
import streamlit as st 

st.title("YOLO Person Counter")

model = YOLO("yolov8n.pt")

if(st.button("Open Webcam")):
    cap = cv2.VideoCapture(0)
    while True:
        ret,frame = cap.read()
        if not ret:
            break
        result = model(frame, conf=0.4)
        count = 0
        
        for box in result[0].boxes:
            specification = int(box.cls)
            if(specification==0):
                count+=1
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,225),2)
        cv2.putText(frame,f"people in frame : {count}",(10,30), cv2.FONT_ITALIC, 0.6, (0,225,0),2)
        cv2.imshow("webcame view", frame)
        if(cv2.waitKey(1) &  0xFF== ord('q')):
            break
    cap.release()
    cv2.destroyAllWindows()
