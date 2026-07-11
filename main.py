import streamlit as st
from PIL import Image
import numpy as np
import cv2
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="사진 분석기",
    page_icon="📷",
    layout="wide"
)

st.title("📷 AI 사진 분석기")
st.write("사진을 업로드하면 다양한 정보를 분석합니다.")

uploaded_file = st.file_uploader(
    "사진을 업로드하세요.",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1,1])

    with col1:
        st.image(image, caption="업로드한 사진", use_container_width=True)

    img = np.array(image)

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    height, width = img.shape[:2]

    with col2:
        st.subheader("📊 기본 정보")
        st.write(f"가로 : {width}px")
        st.write(f"세로 : {height}px")
        st.write(f"비율 : {round(width/height,2)}")

    st.divider()

    st.subheader("🎨 대표 색상 분석")

    pixels = img.reshape((-1,3))

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans.fit(pixels)

    colors = kmeans.cluster_centers_.astype(int)

    cols = st.columns(5)

    for i, color in enumerate(colors):
        rgb = tuple(color)
        hex_color = '#%02x%02x%02x' % rgb

        cols[i].markdown(
            f"""
            <div style="
                width:100%;
                height:80px;
                background:{hex_color};
                border-radius:10px;">
            </div>
            """,
            unsafe_allow_html=True
        )
        cols[i].write(hex_color)

    st.divider()

    st.subheader("😊 얼굴 감지")

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    img_face = img.copy()

    for (x, y, w, h) in faces:
        cv2.rectangle(
            img_face,
            (x, y),
            (x+w, y+h),
            (0,255,0),
            3
        )

    st.image(
        img_face,
        caption=f"감지된 얼굴 수 : {len(faces)}",
        use_container_width=True
    )

    st.success("분석 완료!")
