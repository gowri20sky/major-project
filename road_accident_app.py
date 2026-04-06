import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
import numpy as np
import time
import tempfile
import pandas as pd
from collections import deque
from PIL import Image
import os
import warnings
import plotly.express as px

warnings.filterwarnings("ignore")

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Road Accident Detection",
    page_icon="🚨",
    layout="wide"
)

# =========================
# GLOBAL CONFIG
# =========================
MODEL_PATH = "models/best_model_epoch4_acc1.0000.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VEHICLE_CLASSES = [2,3,5,7]

# =========================
# SESSION STATE
# =========================
for k,v in {
    "alerts":[],
    "times":[],
    "preds":[]
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================
# HEADER
# =========================
st.title("🚨 RoadSafe AI")
st.subheader("Video Based Road Accident Detection System")

# =========================
# LOAD CLASSIFIER
# =========================
@st.cache_resource
def load_classifier():

    if not os.path.exists(MODEL_PATH):
        return None, ["No Accident"]

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    class_names = checkpoint.get(
        "class_names",
        ["No Accident","Minor Accident","Major Accident","Severe Collision"]
    )

    model = models.resnet50(pretrained=False)
    num_feats = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(num_feats,512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512,len(class_names))
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model,class_names


classifier,class_names = load_classifier()

# =========================
# IMAGE TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

def classify(img):

    if classifier is None:
        return "No Accident",0.0

    t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = classifier(t)
        prob = torch.softmax(out,dim=1)[0]
        idx = torch.argmax(prob).item()

    return class_names[idx],float(prob[idx])

# =========================
# LOAD YOLO
# =========================
@st.cache_resource
def load_yolo():
    from ultralytics import YOLO
    return YOLO("yolov8n.pt")

yolo = load_yolo()

# =========================
# OPTICAL FLOW
# =========================
def optical_flow(prev,curr,box):

    x1,y1,x2,y2 = map(int,box)

    roi1 = prev[y1:y2,x1:x2]
    roi2 = curr[y1:y2,x1:x2]

    if roi1.size == 0 or roi2.size == 0:
        return 0

    flow = cv2.calcOpticalFlowFarneback(
        roi1,roi2,None,
        0.5,1,9,2,5,1.1,0
    )

    mag,_ = cv2.cartToPolar(flow[...,0],flow[...,1])

    return float(np.mean(mag))

# =========================
# CORE PROCESSING
# =========================
def process(generator):

    prev_gray=None
    history=deque(maxlen=10)

    for frame in generator():

        if frame is None:
            break

        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        pil=Image.fromarray(rgb)

        cls,prob=classify(pil)

        boxes=[]

        results=yolo.predict(rgb,imgsz=640,verbose=False)[0]

        for b in results.boxes:

            cls_id=int(b.cls[0])
            conf=float(b.conf[0])

            if cls_id in VEHICLE_CLASSES and conf>0.4:
                boxes.append(b.xyxy[0].tolist())

        collision=False
        impact=0

        if prev_gray is not None:

            for i in range(len(boxes)):

                impact=max(
                    impact,
                    optical_flow(prev_gray,gray,boxes[i])
                )

                for j in range(i+1,len(boxes)):

                    x1,y1,x2,y2=boxes[i]
                    a1,b1,a2,b2=boxes[j]

                    if min(x2,a2)>max(x1,a1) and min(y2,b2)>max(y1,b1):
                        collision=True

        alert = collision and impact>2.0

        history.append(alert)

        persistent=sum(history)>=3

        out=frame.copy()

        for b in boxes:

            x1,y1,x2,y2=map(int,b)

            color=(0,0,255) if persistent else (0,255,0)

            cv2.rectangle(out,(x1,y1),(x2,y2),color,2)

        cv2.putText(
            out,
            f"AI: {cls} ({prob*100:.1f}%)",
            (10,30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255,255,0),
            2
        )

        if persistent:

            cv2.putText(
                out,
                "🚨 Accident Detected",
                (40,120),
                cv2.FONT_HERSHEY_DUPLEX,
                1.3,
                (0,0,255),
                3
            )

        prev_gray=gray

        yield out,persistent,cls,prob

# =========================
# TABS
# =========================
tab1,tab2 = st.tabs([
    "📹 Upload Video",
    "📊 Analytics"
])

# =========================
# VIDEO UPLOAD
# =========================
with tab1:

    video=st.file_uploader(
        "Upload accident video",
        type=["mp4","avi","mov"]
    )

    if video:

        temp=tempfile.NamedTemporaryFile(delete=False)
        temp.write(video.read())

        cap=cv2.VideoCapture(temp.name)

        if st.button("🚀 Process Video"):

            box=st.empty()

            def video_gen():
                while True:
                    ret,f=cap.read()
                    if not ret:
                        break
                    yield f
                cap.release()

            for frame,alert,cls,prob in process(video_gen):

                box.image(frame,channels="BGR")

                if alert:

                    st.error("🚨 ACCIDENT DETECTED!")

                    st.markdown("""
                    ### 🆘 Emergency Help Contacts
                    
                    🚑 Ambulance: 108  
                    🚓 Police: 100  
                    🚒 Fire Station: 101
                    """)

                st.session_state.times.append(time.time())
                st.session_state.alerts.append(int(alert))
                st.session_state.preds.append(cls)

            st.success("Video Processing Completed")

# =========================
# ANALYTICS
# =========================
with tab2:

    if len(st.session_state.times)==0:

        st.info("No analytics yet.")

    else:

        df=pd.DataFrame({

            "time":pd.to_datetime(
                st.session_state.times,
                unit="s"
            ),

            "alert":st.session_state.alerts,
            "severity":st.session_state.preds
        })

        st.metric("Total Frames",len(df))
        st.metric("Accidents Detected",df["alert"].sum())

        fig1=px.line(
            df,
            x="time",
            y="alert",
            title="Accidents Over Time"
        )

        st.plotly_chart(fig1)

        fig2=px.bar(
            x=df["severity"].value_counts().index,
            y=df["severity"].value_counts().values,
            title="Accident Severity Distribution"
        )

        st.plotly_chart(fig2)