import streamlit as st
import cv2
import tempfile
import os
from collections import Counter

from detector import ObjectDetector
from tracker import ObjectTracker


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Object Detection & Tracking",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# SESSION STATE
# ==================================================

if "detection_history" not in st.session_state:
    st.session_state.detection_history = []

if "processed_video" not in st.session_state:
    st.session_state.processed_video = None


# ==================================================
# LOAD MODELS
# ==================================================

@st.cache_resource
def load_detector():

    return ObjectDetector("yolo11n.pt")


@st.cache_resource
def load_tracker():

    return ObjectTracker("yolo11n.pt")


detector = load_detector()
tracker = load_tracker()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("👁️ AI Vision")

    st.write(
        "Real-time object detection and tracking "
        "using YOLO and ByteTrack."
    )

    st.divider()

    st.subheader("✨ Features")

    st.write("✅ YOLO Object Detection")
    st.write("✅ ByteTrack Tracking")
    st.write("✅ Bounding Boxes")
    st.write("✅ Tracking IDs")
    st.write("✅ Object Counting")
    st.write("✅ Confidence Scores")

    st.divider()

    confidence = st.slider(
        "🎯 Detection Confidence",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05
    )

    st.divider()

    st.info(
        """
**Model**

YOLO11 Nano

**Tracker**

ByteTrack
"""
    )


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
# 👁️ AI Object Detection & Tracking

Detect and track objects in **images and videos** using
**YOLO11 + ByteTrack**.
"""
)

st.divider()


# ==================================================
# INPUT MODE
# ==================================================

mode = st.radio(
    "Select Input",
    [
        "📷 Image",
        "🎥 Video"
    ],
    horizontal=True
)


# ==================================================
# IMAGE DETECTION
# ==================================================

if mode == "📷 Image":

    st.subheader("📷 Image Detection")

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ]
    )

    if uploaded_image:

        # Read image bytes
        file_bytes = uploaded_image.read()

        image = cv2.imdecode(
            __import__("numpy").frombuffer(
                file_bytes,
                dtype=__import__("numpy").uint8
            ),
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error(
                "❌ Could not read the uploaded image."
            )

        else:

            with st.spinner(
                "🔍 Detecting objects..."
            ):

                result, detections = detector.detect(
                    image,
                    confidence
                )

            # Convert BGR → RGB
            result_rgb = cv2.cvtColor(
                result,
                cv2.COLOR_BGR2RGB
            )

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Original")

                st.image(
                    cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

            with col2:

                st.subheader("Detected")

                st.image(
                    result_rgb,
                    use_container_width=True
                )

            # ------------------------------------------
            # Detection Statistics
            # ------------------------------------------

            st.divider()

            st.subheader(
                "📊 Detection Results"
            )

            total_objects = len(
                detections
            )

            object_counts = Counter(
                d["class_name"]
                for d in detections
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Objects Detected",
                    total_objects
                )

            with col2:

                st.metric(
                    "Object Types",
                    len(object_counts)
                )

            # ------------------------------------------
            # Object List
            # ------------------------------------------

            if detections:

                st.subheader(
                    "🎯 Detected Objects"
                )

                for detection in detections:

                    st.write(
                        f"**{detection['class_name'].title()}** "
                        f"— "
                        f"{detection['confidence'] * 100:.1f}%"
                    )

            else:

                st.warning(
                    "No objects detected."
                )


# ==================================================
# VIDEO DETECTION & TRACKING
# ==================================================

elif mode == "🎥 Video":

    st.subheader(
        "🎥 Video Detection & Tracking"
    )

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv"
        ]
    )

    if uploaded_video:

        st.video(uploaded_video)

        process_button = st.button(
            "🚀 Start Detection & Tracking",
            use_container_width=True
        )

        if process_button:

            # ------------------------------------------
            # Save Uploaded Video
            # ------------------------------------------

            input_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            input_file.write(
                uploaded_video.read()
            )

            input_file.close()

            # ------------------------------------------
            # Open Video
            # ------------------------------------------

            cap = cv2.VideoCapture(
                input_file.name
            )

            if not cap.isOpened():

                st.error(
                    "❌ Could not open video."
                )

                os.unlink(
                    input_file.name
                )

                st.stop()

            fps = cap.get(
                cv2.CAP_PROP_FPS
            )

            if fps <= 0:
                fps = 30

            width = int(
                cap.get(
                    cv2.CAP_PROP_FRAME_WIDTH
                )
            )

            height = int(
                cap.get(
                    cv2.CAP_PROP_FRAME_HEIGHT
                )
            )

            total_frames = int(
                cap.get(
                    cv2.CAP_PROP_FRAME_COUNT
                )
            )

            # ------------------------------------------
            # Output File
            # ------------------------------------------

            output_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            output_file.close()

            fourcc = cv2.VideoWriter_fourcc(
                *"mp4v"
            )

            writer = cv2.VideoWriter(
                output_file.name,
                fourcc,
                fps,
                (width, height)
            )

            # ------------------------------------------
            # Progress UI
            # ------------------------------------------

            progress = st.progress(0)

            status = st.empty()

            preview = st.empty()

            # ------------------------------------------
            # Process Frames
            # ------------------------------------------

            frame_number = 0

            all_objects = []

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                result, tracks = tracker.track(
                    frame,
                    confidence
                )

                writer.write(
                    result
                )

                frame_number += 1

                all_objects.extend(
                    tracks
                )

                # Preview every few frames
                if frame_number % 10 == 0:

                    preview.image(
                        cv2.cvtColor(
                            result,
                            cv2.COLOR_BGR2RGB
                        ),
                        channels="RGB",
                        use_container_width=True
                    )

                if total_frames > 0:

                    progress_value = (
                        frame_number /
                        total_frames
                    )

                    progress.progress(
                        min(
                            progress_value,
                            1.0
                        )
                    )

                status.write(
                    f"Processing frame "
                    f"{frame_number}/{total_frames}"
                )

            # ------------------------------------------
            # Cleanup
            # ------------------------------------------

            cap.release()
            writer.release()

            os.unlink(
                input_file.name
            )

            progress.progress(1.0)

            status.success(
                "✅ Video processing completed!"
            )

            # ------------------------------------------
            # Save Result
            # ------------------------------------------

            st.session_state.processed_video = (
                output_file.name
            )

            # ------------------------------------------
            # Statistics
            # ------------------------------------------

            st.divider()

            st.subheader(
                "📊 Tracking Statistics"
            )

            unique_ids = set()

            object_types = []

            for track in all_objects:

                if track["track_id"] is not None:

                    unique_ids.add(
                        track["track_id"]
                    )

                object_types.append(
                    track["class_name"]
                )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Frames Processed",
                    frame_number
                )

            with col2:

                st.metric(
                    "Tracked Objects",
                    len(unique_ids)
                )

            with col3:

                st.metric(
                    "Object Types",
                    len(set(object_types))
                )


# ==================================================
# PROCESSED VIDEO
# ==================================================

if st.session_state.processed_video:

    st.divider()

    st.subheader(
        "🎬 Processed Video"
    )

    try:

        with open(
            st.session_state.processed_video,
            "rb"
        ) as video_file:

            video_bytes = video_file.read()

        st.video(
            video_bytes
        )

        st.download_button(
            label="📥 Download Processed Video",
            data=video_bytes,
            file_name="detected_tracking.mp4",
            mime="video/mp4",
            use_container_width=True
        )

    except FileNotFoundError:

        st.warning(
            "Processed video is no longer available."
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
<div style="text-align:center;color:gray;padding:10px;">

👁️ <b>AI Object Detection & Tracking</b><br>

Built with ❤️ using Python, OpenCV, YOLO11 and ByteTrack

</div>
""",
    unsafe_allow_html=True
)