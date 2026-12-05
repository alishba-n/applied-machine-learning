import os

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

# Path to the trained YOLOv5 weights (not included in the repo).
# Put the file next to this script, or set the MODEL_PATH environment variable.
MODEL_PATH = os.getenv("MODEL_PATH", "best.pt")
CONFIDENCE_THRESHOLD = 0.2

item_prices = {
    'pencil': 20,
    'scale': 30,
    'eraser': 10,
    'sharpener': 10
}


@st.cache_resource
def load_model(path):
    """Load the custom YOLOv5 model once and reuse it across reruns."""
    return torch.hub.load('ultralytics/yolov5', 'custom', path=path)


# calculate the bill
def calculate_bill(detections):
    bill = {}
    total = 0
    for item in detections:
        name = item['name']
        price = item_prices.get(name, 0)
        if name in bill:
            bill[name]['quantity'] += 1
        else:
            bill[name] = {'price': price, 'quantity': 1}
        total += price
    return bill, total


# annotate the image
def annotate_image(image, detections):
    draw = ImageDraw.Draw(image)
    for item in detections:
        name = item['name']
        box = item['box']
        draw.rectangle([box[0], box[1], box[2], box[3]], outline='red', width=3)
        draw.text((box[0], box[1] - 10), name, fill='red')
    return image


st.set_page_config(page_title="Stationery Item Billing", layout="centered")
st.title("Detection and Bill Output")
st.markdown("Upload an image of stationery items (eraser, pencil, sharpener, scale) to detect them and calculate the bill.")

model = load_model(MODEL_PATH)

uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    image = Image.open(uploaded_image).convert("RGB")
    img_array = np.array(image)

    results = model(img_array)

    detections = []
    for det in results.xyxy[0]:
        x1, y1, x2, y2, conf, cls = det
        if conf > CONFIDENCE_THRESHOLD:
            class_name = results.names[int(cls)]
            detections.append({
                'name': class_name,
                'confidence': float(conf),
                'box': [float(x1), float(y1), float(x2), float(y2)]
            })

    bill, total = calculate_bill(detections)

    annotated_image = annotate_image(image.copy(), detections)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detected Items")
        st.image(annotated_image, use_container_width=True)

    st.markdown("---")
    st.subheader("Itemized Bill")

    if bill:
        bill_df = pd.DataFrame([
            {"Item": item.capitalize(), "Quantity": details["quantity"], "Unit Price": f"${details['price']:.2f}",
             "Total": f"${details['price'] * details['quantity']:.2f}"}
            for item, details in bill.items()
        ])
        st.table(bill_df)
        st.markdown(f"### Total: **${total:.2f}**")
    else:
        st.warning("No stationery items detected.")
