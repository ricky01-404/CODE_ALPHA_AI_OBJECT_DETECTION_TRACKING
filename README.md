
# 👁️ AI Object Detection & Tracking

An AI-powered computer vision application that detects and tracks objects in images and videos using **YOLO11** and **ByteTrack**. The application provides bounding boxes, object classes, confidence scores, tracking IDs, object counts, and processed video output through an interactive **Streamlit** interface.

## ✨ Features

* 🎯 Real-time object detection
* 🆔 Object tracking with persistent IDs
* 📦 Bounding boxes around detected objects
* 📊 Confidence scores
* 🔢 Object counting
* 📷 Image detection
* 🎥 Video detection and tracking
* 📈 Tracking statistics
* 📥 Download processed videos
* 🎨 Interactive Streamlit interface
* ⚙️ Adjustable detection confidence

## 🛠️ Technologies Used

* **Python**
* **YOLO11**
* **Ultralytics**
* **OpenCV**
* **ByteTrack**
* **Streamlit**
* **NumPy**
* **Pandas**

## 🧠 How It Works

The application follows this pipeline:

```text
Image / Video
     ↓
   OpenCV
     ↓
   YOLO11
     ↓
Object Detection
     ↓
  ByteTrack
     ↓
Object Tracking
     ↓
Bounding Boxes + IDs
     ↓
Object Statistics
```

YOLO11 identifies objects and provides their class and confidence score. ByteTrack then associates detected objects across video frames and assigns persistent tracking IDs.

## 📂 Project Structure

```text
AI-Object-Detection-Tracking/
│
├── app.py
├── detector.py
├── tracker.py
├── test_detector.py
├── test_tracker.py
├── test_yolo.py
├── requirements.txt
├── README.md
├── .gitignore
├── yolo11n.pt
│
├── assets/
│   └── styles.css
│
├── input/
│   └── test.jpg
│
└── output/
    └── detected.jpg
```

> **Note:** The YOLO model file may be downloaded automatically by Ultralytics. Avoid committing large model files to GitHub unless required.

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/AI-Object-Detection-Tracking.git
```

### 2. Open the Project

```bash
cd AI-Object-Detection-Tracking
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

## 📷 Image Detection

1. Select **Image** mode.
2. Upload an image.
3. Adjust the confidence threshold.
4. The application detects available objects.
5. Bounding boxes and confidence scores are displayed.
6. Detection statistics are shown below the image.

## 🎥 Video Detection & Tracking

1. Select **Video** mode.
2. Upload an MP4, AVI, MOV, or MKV video.
3. Click **Start Detection & Tracking**.
4. YOLO detects objects in each frame.
5. ByteTrack assigns tracking IDs.
6. The processed video is generated.
7. Download the processed video from the application.

## 📊 Output Information

The application provides:

* Total objects detected
* Number of object types
* Number of processed frames
* Number of tracked objects
* Object class
* Detection confidence
* Tracking ID

## 🎯 Example

For a video containing multiple people and vehicles, the application can produce results such as:

```text
Person — ID 1 — 94%
Person — ID 2 — 89%
Car — ID 3 — 91%
```

The tracking ID remains associated with the same detected object across consecutive frames.

## 🔧 Configuration

The detection confidence threshold can be adjusted from the sidebar.

Example:

```text
0.30 → More detections, potentially more false positives
0.50 → Balanced detection
0.70 → More confident detections
```

## 📌 CodeAlpha Internship

**Internship:** CodeAlpha Artificial Intelligence Internship

**Task:** Task 4 — Object Detection and Tracking

### Requirements Covered

* ✅ Real-time/video input using OpenCV
* ✅ Pre-trained YOLO object detection model
* ✅ Frame-by-frame object detection
* ✅ Bounding boxes and labels
* ✅ Object tracking using ByteTrack
* ✅ Tracking IDs
* ✅ Interactive user interface

## 🚀 Future Improvements

* Webcam-based real-time detection
* FPS monitoring
* Object-specific counting
* Detection analytics dashboard
* Multiple YOLO model options
* Database-based tracking history
* Cloud deployment
* Alert system for specific objects

## 👨‍💻 Author

**Rithvikesh**

Developed as part of the **CodeAlpha Artificial Intelligence Internship**.

## 📜 License

This project was developed for educational and internship purposes.
