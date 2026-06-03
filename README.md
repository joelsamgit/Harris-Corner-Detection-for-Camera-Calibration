# ♟️ Chessboard Corner Detection for Camera Calibration

An interactive Streamlit-based web application that performs high-precision chessboard corner detection and sub-pixel refinement, a foundational step in camera calibration workflows.

The application utilizes OpenCV's implementation of **Harris Corner Detection** and **Sub-pixel Corner Refinement** to pinpoint inner chessboard corners with pixel and sub-pixel accuracy.

---

## 🚀 Features

- **Interactive File Upload**: Easy uploading of JPG, JPEG, and PNG chessboard images.
- **Harris Corner Detection**: Extracts coarse corner locations by measuring gradient variations.
- **Sub-Pixel Refinement**: Leverages `cv2.cornerSubPix` to refine corner coordinates beyond integer pixel boundaries.
- **Side-by-Side Comparison**: Visually compare the original image and the processed image with detected corners highlighted in green.
- **Real-Time Corner Counting**: Displays the exact number of refined corners successfully detected.

---

## 🧠 Algorithmic Workflow

The application implements corner detection using the following computer vision pipeline:

1. **Grayscale Conversion & Formatting**: The uploaded BGR image is converted to grayscale and then to `float32` representation to meet mathematical precision requirements.
2. **Harris Corner Response**: The corner response score ($R$) is calculated for every pixel using:
   $$R = \det(M) - k \cdot (\text{trace}(M))^2$$
   where $M$ is the structure tensor (second-moment matrix) and $k = 0.04$.
3. **Thresholding & Dilation**: The corner response map is dilated to highlight local maxima. A threshold is applied to filter out points with response scores below 1% of the maximum score.
4. **Centroid Extraction**: Centroids of the connected component regions are extracted to establish coarse pixel-level corner candidates.
5. **Sub-Pixel Refinement**: The coordinates are iteratively refined inside a $5 \times 5$ search window using dot-product minimization, yielding sub-pixel coordinates.
6. **Visualization**: Refined corners are plotted as green circles on the original image and displayed in the application UI.

---

## 🛠️ Prerequisites & Installation

### 1. Set Up Your Environment
It is recommended to run this project in a Python virtual environment. You can activate the existing `venv_calib` folder or create a new one:

```bash
# Create a virtual environment (optional)
python -m venv venv

# Activate on Windows (PowerShell)
.\venv_calib\Scripts\Activate.ps1
# or command prompt:
.\venv_calib\Scripts\activate.bat
```

### 2. Install Dependencies
Install the required packages using `pip`:

```bash
pip install streamlit opencv-python numpy Pillow
```

---

## 💻 How to Run

Launch the Streamlit app by running the following command in your terminal:

```bash
streamlit run chessboard_detector.py
```

Once the development server starts, it will automatically open in your default browser (usually at `http://localhost:8501`).

---

## 📂 Project Structure

```text
├── chessboard_detector.py   # Main Streamlit application and OpenCV pipeline
├── README.md                # Project documentation
└── venv_calib/              # Python virtual environment (optional/localized)
```
