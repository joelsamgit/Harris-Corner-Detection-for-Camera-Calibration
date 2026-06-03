import streamlit as st
import cv2
import numpy as np
import time
import textwrap
from io import BytesIO
from PIL import Image

# --- Page Configuration ---
st.set_page_config(
    page_title="Harris Chessboard Corner Detector | Portfolio",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS Styling ---
def inject_custom_css():
    st.markdown(textwrap.dedent("""<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500;700&display=swap');
html, body, .stApp {
    background-color: #0b0d13;
    color: #e2e8f0;
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
}
h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -0.02em;
}
.glass-card {
    background: rgba(20, 26, 42, 0.55);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.75rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    border-color: rgba(99, 102, 241, 0.25);
    box-shadow: 0 10px 40px rgba(99, 102, 241, 0.05);
}
.hero-wrapper {
    background: radial-gradient(circle at top right, rgba(99, 102, 241, 0.12), transparent 45%),
                radial-gradient(circle at bottom left, rgba(236, 72, 153, 0.08), transparent 45%),
                rgba(20, 26, 42, 0.4);
    border-radius: 20px;
    padding: 3rem 2.5rem;
    text-align: center;
    margin-bottom: 2.5rem;
    border: 1px solid rgba(255, 255, 255, 0.06);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
}
.hero-badge {
    background: linear-gradient(90deg, rgba(99, 102, 241, 0.2), rgba(168, 85, 247, 0.2));
    border: 1px solid rgba(99, 102, 241, 0.4);
    color: #c7d2fe;
    padding: 0.35rem 1rem;
    border-radius: 50px;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    display: inline-block;
    margin-bottom: 1.25rem;
}
.hero-title {
    font-size: 2.85rem;
    font-weight: 800;
    line-height: 1.2;
    background: linear-gradient(135deg, #a5b4fc 0%, #c084fc 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 1rem;
}
.hero-subtitle {
    font-size: 1.15rem;
    color: #94a3b8;
    max-width: 800px;
    margin: 0 auto;
    font-weight: 300;
    line-height: 1.6;
}
.feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 1.25rem;
    margin-bottom: 2rem;
}
.feature-card {
    background: rgba(24, 30, 48, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 14px;
    padding: 1.5rem;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    height: 100%;
}
.feature-card:hover {
    transform: translateY(-5px);
    border-color: rgba(99, 102, 241, 0.4);
    background: rgba(30, 38, 60, 0.6);
    box-shadow: 0 12px 30px rgba(99, 102, 241, 0.15);
}
.feature-icon-wrapper {
    width: 44px;
    height: 44px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(139, 92, 246, 0.2) 100%);
    border: 1px solid rgba(99, 102, 241, 0.3);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 1rem;
    color: #a5b4fc;
    font-size: 1.4rem;
}
.feature-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #f8fafc;
    margin-bottom: 0.5rem;
}
.feature-description {
    font-size: 0.85rem;
    color: #94a3b8;
    line-height: 1.5;
}
.stFileUploader {
    background-color: rgba(20, 26, 42, 0.4) !important;
    border: 2px dashed rgba(99, 102, 241, 0.3) !important;
    border-radius: 14px !important;
    padding: 1.5rem !important;
    transition: all 0.3s ease !important;
}
.stFileUploader:hover {
    border-color: #818cf8 !important;
    background-color: rgba(99, 102, 241, 0.05) !important;
}
div.stButton > button {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border: none !important;
    padding: 0.65rem 2rem !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    font-size: 1rem !important;
    width: 100% !important;
    height: auto !important;
}
div.stButton > button:hover {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
}
div.stButton > button:active {
    transform: translateY(0px) !important;
}
div.stDownloadButton > button {
    background: linear-gradient(135deg, #059669 0%, #10b981 100%) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border: none !important;
    padding: 0.65rem 2rem !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    font-size: 1rem !important;
    width: 100% !important;
}
div.stDownloadButton > button:hover {
    background: linear-gradient(135deg, #10b981 0%, #34d399 100%) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(16, 185, 129, 0.5) !important;
}
section.stSidebar {
    background-color: #07090e !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
}
.stTabs button {
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    color: #94a3b8 !important;
    transition: all 0.2s ease !important;
}
.stTabs button[aria-selected="true"] {
    color: #818cf8 !important;
    border-bottom-color: #818cf8 !important;
}
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.custom-metric-card {
    background: rgba(24, 30, 48, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 1.25rem;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    transition: all 0.2s ease;
}
.custom-metric-card:hover {
    border-color: rgba(99, 102, 241, 0.2);
    background: rgba(30, 38, 60, 0.55);
}
.custom-metric-icon {
    font-size: 1.5rem;
    color: #818cf8;
    margin-bottom: 0.5rem;
}
.custom-metric-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.2;
}
.custom-metric-label {
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: 0.35rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.08) 20%, rgba(255, 255, 255, 0.08) 80%, transparent);
    margin: 2.5rem 0;
}
.step-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    margin: 1.5rem 0;
}
.step-item {
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    background: rgba(24, 30, 48, 0.3);
    border: 1px solid rgba(255, 255, 255, 0.04);
    border-radius: 10px;
    padding: 1rem;
}
.step-number {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    color: #ffffff;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.9rem;
    flex-shrink: 0;
}
.step-text {
    font-size: 0.95rem;
    color: #e2e8f0;
}
.step-text strong {
    color: #ffffff;
}
.zoom-comparison {
    display: flex;
    gap: 1.5rem;
    justify-content: center;
    margin-top: 1rem;
    flex-wrap: wrap;
}
.zoom-image-container {
    text-align: center;
    background: rgba(0, 0, 0, 0.4);
    border: 1px solid rgba(255,255,255,0.06);
    padding: 1rem;
    border-radius: 12px;
    flex: 1;
    min-width: 250px;
}
.custom-footer {
    text-align: center;
    padding: 2rem 0;
    font-size: 0.9rem;
    color: #64748b;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
    margin-top: 3.5rem;
}
.custom-footer a {
    color: #818cf8;
    text-decoration: none;
}
.custom-footer a:hover {
    text-decoration: underline;
}
</style>
"""), unsafe_allow_html=True)

# --- Core Algorithm: Harris Corner Detection & Sub-pixel Refinement ---
def detect_harris_corners(img_array, block_size, ksize, k, threshold_ratio, subpix_win_size):
    """
    Applies Harris Corner Detection and Sub-pixel refinement to the image.
    Returns:
        result_img (np.ndarray): Color image with drawn corners.
        corners_subpix (np.ndarray): Sub-pixel corner coordinates.
        coarse_corners (np.ndarray): Coarse centroid coordinates.
        corner_count (int): Number of corners.
        max_response (float): Maximum response value in the Harris matrix.
    """
    # 1. Convert to Grayscale and float32
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    gray_float = np.float32(gray)

    # 2. Harris Corner Detection
    # R = det(M) - k * (trace(M))^2
    dst = cv2.cornerHarris(gray_float, block_size, ksize, k)
    
    # Save maximum response before dilation
    raw_max_response = float(dst.max())

    # Dilate the result to highlight the corners (matching the original codebase)
    dst = cv2.dilate(dst, None)
    max_response = float(dst.max())

    # 3. Threshold to identify coarse corner regions
    # Keep responses greater than threshold_ratio % of maximum response
    ret, dst_thresh = cv2.threshold(dst, threshold_ratio * max_response, 255, 0)
    dst_thresh = np.uint8(dst_thresh)

    # 4. Find centroids of coarse corner regions
    ret, labels, stats, centroids = cv2.connectedComponentsWithStats(dst_thresh)

    # 5. Sub-pixel refinement on the centroids
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
    
    result_img = img_array.copy()
    corners_subpix = np.array([])
    coarse_corners = np.array([])
    
    # Check if any components were found beyond the background (label 0)
    if len(centroids) > 1:
        coarse_corners = np.float32(centroids[1:])
        
        try:
            # Refine corners (excluding the first component, which is the background)
            corners_subpix = cv2.cornerSubPix(
                gray, 
                coarse_corners,  # Start from index 1 to skip background centroid
                (subpix_win_size, subpix_win_size),  # Search window half-size
                (-1, -1), 
                criteria
            )
            
            # 6. Draw the refined corners on the original color image
            for corner in corners_subpix:
                # Reshape for drawing
                x, y = map(int, corner.ravel())
                # Draw a green circle at the sub-pixel accurate corner
                cv2.circle(result_img, (x, y), 5, (0, 255, 0), 2)
        except Exception as e:
            # Fallback to coarse centroids if cornerSubPix fails
            corners_subpix = coarse_corners
            for corner in corners_subpix:
                x, y = map(int, corner.ravel())
                cv2.circle(result_img, (x, y), 5, (0, 0, 255), 2) # Draw in red for fallback
            st.sidebar.error(f"Sub-pixel error: {str(e)}")

        return result_img, corners_subpix, coarse_corners, len(corners_subpix), raw_max_response
    else:
        return img_array, corners_subpix, coarse_corners, 0, raw_max_response


def generate_zoom_comparison(img_bgr, coarse_xy, refined_xy, patch_size=16, scale=16):
    """
    Creates upscaled visualizations comparing coarse and refined corner positions.
    Renders pixel grid boundaries to illustrate mathematical accuracy.
    """
    coarse_x, coarse_y = coarse_xy
    refined_x, refined_y = refined_xy
    h, w = img_bgr.shape[:2]
    
    half_size = patch_size // 2
    
    # Calculate crop boundaries (ensure we stay within image limits)
    x_min = max(0, int(coarse_x) - half_size)
    x_max = min(w, int(coarse_x) + half_size)
    y_min = max(0, int(coarse_y) - half_size)
    y_max = min(h, int(coarse_y) + half_size)
    
    # Crop the original patch
    patch_orig = img_bgr[y_min:y_max, x_min:x_max].copy()
    
    # Upscale crops using Nearest Neighbor to make pixel blocks distinct
    upscaled_coarse = cv2.resize(patch_orig, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    upscaled_refined = upscaled_coarse.copy()
    
    # Draw gray pixel grid borders
    for img in [upscaled_coarse, upscaled_refined]:
        h_up, w_up = img.shape[:2]
        for x in range(0, w_up, scale):
            cv2.line(img, (x, 0), (x, h_up), (70, 70, 70), 1)
        for y in range(0, h_up, scale):
            cv2.line(img, (0, y), (w_up, y), (70, 70, 70), 1)
            
    # Map coordinates to upscaled space
    # Center of a pixel column `px` relative to `x_min` is `(px * scale) + (scale / 2)`
    up_coarse_x = int((coarse_x - x_min) * scale + scale / 2)
    up_coarse_y = int((coarse_y - y_min) * scale + scale / 2)
    
    up_refined_x = int((refined_x - x_min) * scale + scale / 2)
    up_refined_y = int((refined_y - y_min) * scale + scale / 2)
    
    # Draw red crosshair on the coarse patch
    cv2.drawMarker(
        upscaled_coarse, 
        (up_coarse_x, up_coarse_y), 
        (0, 0, 255),  # Red (BGR)
        markerType=cv2.MARKER_CROSS, 
        markerSize=scale + 4, 
        thickness=2
    )
    
    # Draw green circle and tilt crosshair on the refined patch
    cv2.circle(
        upscaled_refined, 
        (up_refined_x, up_refined_y), 
        scale // 2, 
        (0, 255, 0),  # Green (BGR)
        2
    )
    cv2.drawMarker(
        upscaled_refined, 
        (up_refined_x, up_refined_y), 
        (0, 255, 0), 
        markerType=cv2.MARKER_TILTED_CROSS, 
        markerSize=scale // 2, 
        thickness=1
    )
    
    return upscaled_coarse, upscaled_refined


# --- Session State Initializer ---
if "processed" not in st.session_state:
    st.session_state.processed = False
if "prev_uploaded_file" not in st.session_state:
    st.session_state.prev_uploaded_file = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = {}

# --- Application Rendering ---
inject_custom_css()

# --- HERO SECTION ---
st.markdown(textwrap.dedent("""
<div class="hero-wrapper">
    <span class="hero-badge"><i class="fa-solid fa-bolt-lightning"></i> COMPUTER VISION ACCELERATOR</span>
    <div class="hero-title">Harris Chessboard Corner Detector</div>
    <div class="hero-subtitle">
        An interactive, high-precision calibration preprocessor. Adjust mathematical parameters in real-time,
        detect structural features, and inspect refined coordinates at sub-pixel levels.
    </div>
</div>
"""), unsafe_allow_html=True)

# --- FEATURE CARDS ---
st.markdown(textwrap.dedent("""
<div class="feature-grid">
    <div class="feature-card">
        <div class="feature-icon-wrapper"><i class="fa-solid fa-vector-square"></i></div>
        <div class="feature-title">Harris Operator</div>
        <div class="feature-description">
            Extracts feature points by evaluating second-moment gradients in a local sliding window.
        </div>
    </div>
    <div class="feature-card">
        <div class="feature-icon-wrapper"><i class="fa-solid fa-expand"></i></div>
        <div class="feature-title">Sub-Pixel Accuracy</div>
        <div class="feature-description">
            Minimizes dot-product of spatial gradients to locate corners beyond standard grid limits.
        </div>
    </div>
    <div class="feature-card">
        <div class="feature-icon-wrapper"><i class="fa-solid fa-camera"></i></div>
        <div class="feature-title">Calibration Support</div>
        <div class="feature-description">
            Supports chessboard calibration setups to build radial and tangential lens correction matrices.
        </div>
    </div>
    <div class="feature-card">
        <div class="feature-icon-wrapper"><i class="fa-solid fa-magnifying-glass-chart"></i></div>
        <div class="feature-title">Interactive Zoom</div>
        <div class="feature-description">
            Magnifies local pixel grid structures to compare coarse centroids and refined coordinates side-by-side.
        </div>
    </div>
</div>
"""), unsafe_allow_html=True)

# --- SIDEBAR PARAMETERS PANEL ---
with st.sidebar:
    st.markdown("### <i class='fa-solid fa-sliders' style='color:#818cf8;'></i> Control Panel", unsafe_allow_html=True)
    st.markdown("Fine-tune the computer vision parameters to optimize the keypoint search.")
    
    st.markdown("#### **Harris Settings**")
    block_size = st.slider(
        "Block Size (Neighborhood)", 
        min_value=2, max_value=12, value=2, step=1,
        help="Neighborhood size for calculating second-moment matrix local derivatives."
    )
    ksize = st.selectbox(
        "Sobel Aperture Size", 
        options=[3, 5, 7], index=0,
        help="Aperture size for the Sobel operator. Must be odd."
    )
    k = st.slider(
        "Harris Parameter (k)", 
        min_value=0.01, max_value=0.20, value=0.04, step=0.01,
        help="Harris detector free parameter in the response formula. Typically 0.04 - 0.06."
    )
    threshold_ratio = st.slider(
        "Response Threshold (%)", 
        min_value=0.1, max_value=10.0, value=1.0, step=0.1,
        help="Percentage of the maximum response matrix score below which coordinates are filtered out."
    ) / 100.0
    
    st.markdown("---")
    st.markdown("#### **Sub-Pixel Refinement**")
    subpix_win_size = st.slider(
        "Search Window Half-Size", 
        min_value=3, max_value=15, value=5, step=1,
        help="Half of the side length of the search window. E.g., 5 means a 11x11 search window."
    )
    
    st.markdown("---")
    st.markdown("#### **Algorithm Reference**")
    st.markdown(textwrap.dedent(
        """
        <div style='background: rgba(255,255,255,0.03); border-radius: 8px; padding: 0.75rem; border: 1px solid rgba(255,255,255,0.05); font-size: 0.85rem; line-height: 1.4; color: #94a3b8;'>
        <strong>Harris Response Metric:</strong><br>
        <code style='color: #818cf8;'>R = det(M) - k * trace(M)²</code><br><br>
        Corners satisfy <code style='color: #818cf8;'>R > threshold</code>,<br>
        Edges satisfy <code style='color: #818cf8;'>R < 0</code>,<br>
        Flat regions satisfy <code style='color: #818cf8;'>|R| ≈ 0</code>.
        </div>
        """
    ), unsafe_allow_html=True)

# Track parameters to reset processed state if any parameter is changed
current_params = {
    "block_size": block_size,
    "ksize": ksize,
    "k": k,
    "threshold_ratio": threshold_ratio,
    "subpix_win_size": subpix_win_size
}

if "prev_params" not in st.session_state:
    st.session_state.prev_params = current_params

if st.session_state.prev_params != current_params:
    st.session_state.processed = False
    st.session_state.prev_params = current_params

# --- UPLOAD CARD ---
st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
st.markdown("### <i class='fa-solid fa-cloud-arrow-up' style='color:#818cf8;'></i> Upload Calibration Target", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Choose a Chessboard Calibration Image (JPG, JPEG, or PNG)", 
    type=['jpg', 'jpeg', 'png']
)

# Reset processed state if a new file is uploaded
if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.prev_uploaded_file != file_id:
        st.session_state.processed = False
        st.session_state.prev_uploaded_file = file_id
        st.session_state.processed_data = {}
st.markdown("</div>", unsafe_allow_html=True)

# --- WORKFLOW & PROCESSING ---
if uploaded_file is not None:
    # Read image
    bytes_data = uploaded_file.getvalue()
    file_bytes = np.asarray(bytearray(bytes_data), dtype=np.uint8)
    original_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    h_orig, w_orig, c_orig = original_img.shape
    file_size_kb = len(bytes_data) / 1024.0

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    
    # Columns for upload information
    info_col1, info_col2, info_col3 = st.columns(3)
    with info_col1:
        st.markdown(f"**Filename:** `{uploaded_file.name}`")
    with info_col2:
        st.markdown(f"**Dimensions:** `{w_orig} x {h_orig} px`")
    with info_col3:
        st.markdown(f"**File Size:** `{file_size_kb:.1f} KB`")
    
    st.markdown("---")
    
    col_btn, col_empty = st.columns([1, 2])
    with col_btn:
        detect_clicked = st.button("✨ Detect Corners")
    
    if detect_clicked:
        # Run detection with progress spinner
        with st.spinner("Processing image and executing sub-pixel corner refinement..."):
            time.sleep(0.4) # Add slight pause for loading animation feel
            start_time = time.perf_counter()
            processed_img, corners_subpix, coarse_corners, corner_count, max_resp = detect_harris_corners(
                original_img, block_size, ksize, k, threshold_ratio, subpix_win_size
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            
            # Encode processed image to bytes for download
            is_success, buffer = cv2.imencode(".png", processed_img)
            download_bytes = BytesIO(buffer) if is_success else None

            # Store in session state
            st.session_state.processed_data = {
                "processed_img": processed_img,
                "corners_subpix": corners_subpix,
                "coarse_corners": coarse_corners,
                "corner_count": corner_count,
                "max_resp": max_resp,
                "elapsed_ms": elapsed_ms,
                "download_bytes": download_bytes
            }
            st.session_state.processed = True
            
        st.success(f"Corners detected successfully in {elapsed_ms:.1f} ms!")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Display preview if not processed yet
    if not st.session_state.processed:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### **Uploaded Image Preview**")
        st.image(original_img, channels="BGR", use_column_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# --- RESULTS DASHBOARD ---
if uploaded_file is not None and st.session_state.processed:
    data = st.session_state.processed_data
    processed_img = data["processed_img"]
    corners_subpix = data["corners_subpix"]
    coarse_corners = data["coarse_corners"]
    corner_count = data["corner_count"]
    elapsed_ms = data["elapsed_ms"]
    max_resp = data["max_resp"]
    download_bytes = data["download_bytes"]
    
    # 1. Analytics Cards
    st.markdown("### <i class='fa-solid fa-chart-simple' style='color:#818cf8;'></i> Analytics Dashboard", unsafe_allow_html=True)
    
    st.markdown(textwrap.dedent(f"""
    <div class="metric-grid">
        <div class="custom-metric-card">
            <div class="custom-metric-icon"><i class="fa-solid fa-bullseye"></i></div>
            <div class="custom-metric-value">{corner_count}</div>
            <div class="custom-metric-label">Corners Refined</div>
        </div>
        <div class="custom-metric-card">
            <div class="custom-metric-icon"><i class="fa-solid fa-stopwatch"></i></div>
            <div class="custom-metric-value">{elapsed_ms:.1f} ms</div>
            <div class="custom-metric-label">Execution Speed</div>
        </div>
        <div class="custom-metric-card">
            <div class="custom-metric-icon"><i class="fa-solid fa-arrows-left-right-to-line"></i></div>
            <div class="custom-metric-value">{w_orig}x{h_orig}</div>
            <div class="custom-metric-label">Resolution</div>
        </div>
        <div class="custom-metric-card">
            <div class="custom-metric-icon"><i class="fa-solid fa-wave-square"></i></div>
            <div class="custom-metric-value">{max_resp:.1e}</div>
            <div class="custom-metric-label">Max Response</div>
        </div>
    </div>
    """), unsafe_allow_html=True)

    # 2. Side by side image results
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### <i class='fa-solid fa-images' style='color:#818cf8;'></i> Visual Outputs", unsafe_allow_html=True)
    
    dash_col1, dash_col2 = st.columns(2)
    with dash_col1:
        st.markdown("**Original Image**")
        st.image(original_img, channels="BGR", use_column_width=True)
    with dash_col2:
        st.markdown("**Corner Detection Output**")
        st.image(processed_img, channels="BGR", use_column_width=True)
        
    if download_bytes is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        dl_col, dl_empty = st.columns([1, 2])
        with dl_col:
            st.download_button(
                label="📥 Download Result Image",
                data=download_bytes,
                file_name=f"corners_detected_{uploaded_file.name}",
                mime="image/png"
            )
            
    st.markdown("</div>", unsafe_allow_html=True)

    # 3. Zoom Inspector Panel
    if corner_count > 0:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### <i class='fa-solid fa-magnifying-glass-plus' style='color:#818cf8;'></i> Interactive Sub-Pixel Inspection", unsafe_allow_html=True)
        st.markdown("Zoom in on specific corner coords to see the visual shift from pixel-level centroid approximation to mathematical line intersection.")
        
        inspect_idx = st.slider("Select Corner Point to Inspect", 1, corner_count, 1) - 1
        
        coarse_pt = coarse_corners[inspect_idx]
        refined_pt = corners_subpix[inspect_idx]
        
        # Generate zoom images
        zoom_coarse, zoom_refined = generate_zoom_comparison(original_img, coarse_pt, refined_pt, patch_size=14, scale=18)
        
        # Details layout
        det_col1, det_col2 = st.columns([1, 2])
        with det_col1:
            st.markdown(textwrap.dedent(
                f"""
                <div style='background: rgba(0,0,0,0.25); border-radius: 10px; padding: 1rem; border: 1px solid rgba(255,255,255,0.05); margin-top: 1rem;'>
                    <h5 style='margin-top:0;'>Corner #{inspect_idx + 1} Coordinates</h5>
                    <p style='margin-bottom:0.5rem;'>🔴 <strong>Centroid Estimate:</strong><br><code class='mono'>X: {coarse_pt[0]:.2f}, Y: {coarse_pt[1]:.2f}</code></p>
                    <p style='margin-bottom:0.5rem;'>🟢 <strong>Refined Coordinate:</strong><br><code class='mono'>X: {refined_pt[0]:.4f}, Y: {refined_pt[1]:.4f}</code></p>
                    <p style='margin-bottom:0;'>📐 <strong>Sub-pixel Shift Δ:</strong><br><code class='mono'>dX: {refined_pt[0] - coarse_pt[0]:+.4f}, dY: {refined_pt[1] - coarse_pt[1]:+.4f}</code></p>
                </div>
                """
            ), unsafe_allow_html=True)
            
        with det_col2:
            st.markdown(textwrap.dedent("""
            <div class="zoom-comparison">
                <div class="zoom-image-container">
                    <div style="font-weight: 600; margin-bottom: 0.5rem; color: #f87171;">Coarse Centroid (Red Cross)</div>
            """), unsafe_allow_html=True)
            st.image(zoom_coarse, channels="BGR", width=220)
            st.markdown(textwrap.dedent("""
                </div>
                <div class="zoom-image-container">
                    <div style="font-weight: 600; margin-bottom: 0.5rem; color: #4ade80;">Refined Sub-pixel (Green Target)</div>
            """), unsafe_allow_html=True)
            st.image(zoom_refined, channels="BGR", width=220)
            st.markdown(textwrap.dedent("""
                </div>
            </div>
            """), unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("No corners detected with current settings. Try lowering the Response Threshold (%) or adjusting parameters in the Sidebar Control Panel.")

# --- EDUCATIONAL & EXPLANATORY SECTION ---
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### <i class='fa-solid fa-graduation-cap' style='color:#818cf8;'></i> Theoretical Reference & Engineering Concepts", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["💡 About the Algorithm", "🛠️ How It Works (Step Sequence)", "📷 Camera Calibration & Applications"])

with tab1:
    st.markdown("#### **Harris Corner Detection Theory**")
    st.markdown(
        """
        The **Harris Corner Detector** is a local feature detector proposed by Chris Harris and Mike Stephens in 1988. It identifies feature points by assessing spatial variations in gradient intensities.
        
        A corner is defined as a point where gradients in at least two orthogonal directions are high. If a sliding window is shifted over flat terrain, the image intensity remains constant. If shifted along an edge, it changes only perpendicular to the edge direction. If shifted over a corner, the intensity changes significantly in all directions.
        """
    )
    
    st.markdown("##### **Second-Moment Matrix (Structure Tensor)**")
    st.markdown(
        r"""
        Let $I(x, y)$ be the intensity of a pixel at $(x, y)$. The local changes when shifting the window by $(u, v)$ is approximated using a Taylor series expansion:
        $$E(u, v) \approx [u, v] M \begin{bmatrix} u \\ v \end{bmatrix}$$
        where $M$ is the **second-moment matrix** (or structure tensor):
        $$M = \sum_{x,y} w(x,y) \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$$
        Here, $I_x$ and $I_y$ are the partial derivatives of the image intensity, and $w(x, y)$ is a Gaussian or box filter weighting window.
        """
    )
    
    st.markdown("##### **Harris Response Measure ($R$)**")
    st.markdown(
        r"""
        Computing eigenvalues $\lambda_1, \lambda_2$ of $M$ directly is computationally expensive. Harris and Stephens introduced an alternative score $R$ using the determinant and trace of $M$:
        $$R = \det(M) - k \cdot (\text{trace}(M))^2$$
        $$R = \lambda_1\lambda_2 - k(\lambda_1 + \lambda_2)^2$$
        - **Flat regions**: Both eigenvalues are small, so $|R|$ is small.
        - **Edges**: One eigenvalue is large and the other is small, resulting in $R < 0$.
        - **Corners**: Both eigenvalues are large, resulting in a large positive $R$.
        """
    )

with tab2:
    st.markdown("#### **Algorithm Pipeline Sequence**")
    st.markdown(
        """
        Below is the sequential processing workflow executed by the application when detecting chessboard corners:
        """
    )
    
    st.markdown(textwrap.dedent("""
    <div class="step-container">
        <div class="step-item">
            <div class="step-number">1</div>
            <div class="step-text">
                <strong>Grayscale Conversion:</strong> Color BGR channels are collapsed into a single luminance intensity channel using weighting: <code>Y = 0.299*R + 0.587*G + 0.114*B</code>.
            </div>
        </div>
        <div class="step-item">
            <div class="step-number">2</div>
            <div class="step-text">
                <strong>Gradient Estimation (Sobel):</strong> Spatial derivatives <code>I_x</code> and <code>I_y</code> are calculated over a kernel of size <code>Sobel Aperture</code>.
            </div>
        </div>
        <div class="step-item">
            <div class="step-number">3</div>
            <div class="step-text">
                <strong>Harris Response Calculation:</strong> The structure tensor elements are integrated over a window of <code>Block Size</code>, and response score <code>R</code> is evaluated for each pixel.
            </div>
        </div>
        <div class="step-item">
            <div class="step-number">4</div>
            <div class="step-text">
                <strong>Dilation & Thresholding:</strong> Dilation spreads local maxima, and responses below the <code>Threshold %</code> of maximum score are discarded to suppress noise and non-corners.
            </div>
        </div>
        <div class="step-item">
            <div class="step-number">5</div>
            <div class="step-text">
                <strong>Centroid Localization:</strong> Connected components are computed from the thresholded binary mask. The center of mass (centroids) of each component sets the integer-level corner estimate.
            </div>
        </div>
        <div class="step-item">
            <div class="step-number">6</div>
            <div class="step-text">
                <strong>Sub-Pixel Refinement:</strong> Centroid points are adjusted by minimizing the dot-product of spatial gradients inside a local neighborhood window. Since the gradient vector at a point in the neighborhood is orthogonal to the line connecting it to the true corner, we solve a least-squares system iteratively to obtain sub-pixel coordinates.
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)

with tab3:
    st.markdown("#### **Relevance in Camera Calibration**")
    st.markdown(
        """
        Camera calibration is the process of estimating the intrinsic parameters (focal length, principal point, aspect ratio) and extrinsic parameters (rotation, translation) of a camera.
        
        A planar grid structure like a chessboard is commonly used because:
        1. **Known Geometry**: The physical distance between grid intersections is exactly constant and measurable.
        2. **High Contrast**: The black-and-white grid produces high-contrast gradients, yielding sharp corner signatures.
        3. **Unique Homographies**: Detecting corners yields precise 2D points ($u, v$) which are mapped to physical 3D coordinates ($X, Y, Z$) on a flat reference plane ($Z=0$).
        
        Sub-pixel refinement is **critical** because error in pixel measurements propagates exponentially into intrinsic matrices, causing bad 3D projections, focal length skew, or radial lens distortions.
        """
    )
    
    st.markdown("#### **Computer Vision Applications**")
    st.markdown(
        """
        - **Structure from Motion (SfM) / 3D Reconstruction**: Matches corners across multiple views of an object to reconstruct its 3D mesh.
        - **SLAM (Simultaneous Localization and Mapping)**: Real-time feature tracking for self-driving vehicles and AR/VR systems to map environments.
        - **Visual Odometry**: Tracks keypoints in sequential frames to compute robot movement trajectories.
        - **Industrial Inspection**: Inspecting parts alignment, measurements, and tolerances with pixel-level precision.
        """
    )

# --- FOOTER ---
st.markdown(textwrap.dedent("""
<div class="custom-footer">
    <p>
        <strong>Harris Corner Detector Web Tool</strong> | Built with Streamlit, OpenCV, and NumPy.
    </p>
    <p style="font-size:0.8rem; margin-top:0.5rem; color:#475569;">
        Camera Calibration Preprocessing | Portfolio Demonstration | 2026
    </p>
</div>
"""), unsafe_allow_html=True)