import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import time
import os

# Set page config
st.set_page_config(
    page_title="PPE Detection & Safety Compliance Dashboard",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Mode, Outfit Font, Glassmorphism, KPI cards)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Background styling */
    [data-testid="stAppViewContainer"] {
        background-color: #0f172a;
        color: #e2e8f0;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 28px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #38bdf8 0%, #3b82f6 50%, #6366f1 100%);
    }
    
    .main-header h1 {
        font-size: 2.6rem;
        font-weight: 700;
        margin: 0 0 10px 0;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.025em;
    }
    
    .main-header p {
        font-size: 1.1rem;
        color: #94a3b8;
        margin: 0;
        font-weight: 300;
    }
    
    /* Custom KPI Cards */
    .metric-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 16px;
        margin-bottom: 28px;
    }
    
    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px 16px;
        text-align: center;
        box-shadow: 0 4px 10px -2px rgba(0, 0, 0, 0.2);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 20px -8px rgba(0, 0, 0, 0.4);
        border-color: #475569;
    }
    
    .metric-card.success {
        border-left: 5px solid #10b981;
    }
    
    .metric-card.warning {
        border-left: 5px solid #f59e0b;
    }
    
    .metric-card.danger {
        border-left: 5px solid #ef4444;
    }
    
    .metric-card.info {
        border-left: 5px solid #3b82f6;
    }
    
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1;
    }
    
    /* Alert Banners */
    .violation-banner {
        background: rgba(239, 68, 68, 0.08);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 28px;
        display: flex;
        align-items: center;
        gap: 16px;
        box-shadow: 0 0 20px rgba(239, 68, 68, 0.15);
        animation: pulse-glow 2.5s infinite alternate;
    }
    
    @keyframes pulse-glow {
        0% { box-shadow: 0 0 10px rgba(239, 68, 68, 0.1); border-color: rgba(239, 68, 68, 0.3); }
        100% { box-shadow: 0 0 25px rgba(239, 68, 68, 0.3); border-color: rgba(239, 68, 68, 0.6); }
    }
    
    .violation-icon {
        font-size: 2rem;
        display: flex;
        align-items: center;
    }
    
    .violation-details h3 {
        color: #fca5a5;
        font-size: 1.15rem;
        font-weight: 600;
        margin: 0 0 4px 0;
    }
    
    .violation-details p {
        color: #fecaca;
        font-size: 0.95rem;
        margin: 0;
    }
    
    .compliant-banner {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 28px;
        display: flex;
        align-items: center;
        gap: 16px;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.1);
    }
    
    .compliant-icon {
        font-size: 2rem;
        display: flex;
        align-items: center;
    }
    
    .compliant-details h3 {
        color: #a7f3d0;
        font-size: 1.15rem;
        font-weight: 600;
        margin: 0 0 4px 0;
    }
    
    .compliant-details p {
        color: #d1fae5;
        font-size: 0.95rem;
        margin: 0;
    }
    
    /* Content Blocks */
    .content-block {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .content-block h2 {
        font-size: 1.35rem;
        font-weight: 600;
        margin-top: 0;
        margin-bottom: 18px;
        color: #f1f5f9;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Custom style for sidebar logo card */
    .sidebar-logo {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        margin-bottom: 20px;
    }
    
    .sidebar-logo h2 {
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0;
        color: #38bdf8;
    }
    .sidebar-logo p {
        font-size: 0.8rem;
        color: #94a3b8;
        margin: 4px 0 0 0;
    }
    
    /* Sleek buttons */
    .stButton>button {
        background-color: #3b82f6 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    
    .stButton>button:hover {
        background-color: #2563eb !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4) !important;
    }
    </style>
""", unsafe_allow_html=True)

# App Title Hero
st.markdown("""
    <div class="main-header">
        <h1>👷 DETEKSI APD & KEPATUHAN K3</h1>
        <p>Sistem Deteksi Helm Proyek, Safety Vest, dan Pelanggaran APD Berbasis Computer Vision (YOLOv9)</p>
    </div>
""", unsafe_allow_html=True)

# Load YOLO model
MODEL_PATH = "data/runs/detect/train/weights/best.pt"

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        return None
    try:
        return YOLO(path)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model(MODEL_PATH)

# Class Mapping dictionary based on actual training classes
# Colors are RGB values
CLASS_MAPPING = {
    # Helmet (Green)
    8: {"label": "Helmet", "category": "Helmet", "color": (46, 204, 113)},
    17: {"label": "Helmet", "category": "Helmet", "color": (46, 204, 113)},
    # No Helmet Violation (Red)
    9: {"label": "No Helmet", "category": "No-Helmet", "color": (231, 76, 60)},
    18: {"label": "No Helmet", "category": "No-Helmet", "color": (231, 76, 60)},
    20: {"label": "No Helmet", "category": "No-Helmet", "color": (231, 76, 60)},
    # Vest (Blue)
    12: {"label": "Safety Vest", "category": "Vest", "color": (52, 152, 219)},
    14: {"label": "Safety Vest", "category": "Vest", "color": (52, 152, 219)},
    15: {"label": "Safety Vest", "category": "Vest", "color": (52, 152, 219)},
    16: {"label": "Safety Vest", "category": "Vest", "color": (52, 152, 219)},
    23: {"label": "Safety Vest", "category": "Vest", "color": (52, 152, 219)},
    24: {"label": "Safety Vest", "category": "Vest", "color": (52, 152, 219)},
    # No Vest Violation (Orange)
    10: {"label": "No Vest", "category": "No-Vest", "color": (230, 126, 34)},
    19: {"label": "No Vest", "category": "No-Vest", "color": (230, 126, 34)},
    21: {"label": "No Vest", "category": "No-Vest", "color": (230, 126, 34)},
    # Workers / Persons (Purple)
    11: {"label": "Person", "category": "Person", "color": (155, 89, 182)},
    25: {"label": "Worker", "category": "Person", "color": (155, 89, 182)},
    # Other PPE classes (Yellow)
    5: {"label": "Glass", "category": "Other", "color": (241, 196, 15)},
    6: {"label": "Gloves", "category": "Other", "color": (241, 196, 15)},
    7: {"label": "Goggles", "category": "Other", "color": (241, 196, 15)},
    13: {"label": "Safety Boot", "category": "Other", "color": (241, 196, 15)},
    22: {"label": "Protective Suit", "category": "Other", "color": (241, 196, 15)}
}

# Drawing helper
def draw_detections(image_np, boxes, class_mapping, filter_categories):
    annotated_img = image_np.copy()
    detections_summary = []
    
    counts = {
        "helmet": 0,
        "no_helmet": 0,
        "vest": 0,
        "no_vest": 0,
        "person": 0,
        "other": 0
    }
    
    for box in boxes:
        xyxy = box.xyxy[0].tolist()
        x1, y1, x2, y2 = map(int, xyxy)
        
        class_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        
        # Map class details
        if class_id in class_mapping:
            mapping = class_mapping[class_id]
        else:
            class_name = model.names[class_id] if model else f"Class {class_id}"
            mapping = {"label": class_name, "category": "Other", "color": (120, 120, 120)}
            
        category = mapping["category"]
        label = mapping["label"]
        color = mapping["color"]
        
        # Convert RGB to BGR for OpenCV
        bgr_color = (color[2], color[1], color[0])
        
        # Check sidebar filter
        if category not in filter_categories:
            continue
            
        # Draw clean glowing box
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), bgr_color, 2)
        
        # Add slight shadow to the box for glow effect
        cv2.rectangle(annotated_img, (x1-1, y1-1), (x2+1, y2+1), (0,0,0), 1)
        
        # Increment category counts
        if category == "Helmet":
            counts["helmet"] += 1
        elif category == "No-Helmet":
            counts["no_helmet"] += 1
        elif category == "Vest":
            counts["vest"] += 1
        elif category == "No-Vest":
            counts["no_vest"] += 1
        elif category == "Person":
            counts["person"] += 1
        else:
            counts["other"] += 1
            
        # Create text tag
        label_text = f"{label} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Draw tag box above detection
        label_y = max(y1, h + 10)
        cv2.rectangle(annotated_img, (x1, label_y - h - 10), (x1 + w + 10, label_y), bgr_color, -1)
        cv2.putText(annotated_img, label_text, (x1 + 5, label_y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        detections_summary.append({
            "label": label,
            "category": category,
            "confidence": conf,
            "box": (x1, y1, x2, y2)
        })
        
    return annotated_img, detections_summary, counts

# Custom trigger alarm HTML code
def trigger_audio_alarm():
    audio_html = """
        <audio autoplay class="audio-element" style="display:none;">
            <source src="https://assets.mixkit.co/active_storage/sfx/2869/2869-500.wav" type="audio/wav">
        </audio>
    """
    st.markdown(audio_html, unsafe_allow_html=True)

# Build Sidebar
st.sidebar.markdown("""
    <div class="sidebar-logo">
        <h2>🛡️ SAFEGUARD VISION</h2>
        <p>PPE AI Monitor v1.0</p>
    </div>
""", unsafe_allow_html=True)

st.sidebar.header("⚙️ Konfigurasi Deteksi")

if model is None:
    st.sidebar.error("⚠️ File best.pt tidak ditemukan!")
    st.sidebar.info(f"Harap pastikan file model berada pada: {MODEL_PATH}")
else:
    st.sidebar.success("✅ Model YOLOv9 loaded successfully!")

# Slider adjustments
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 1.00, 0.40, 0.05)
iou_threshold = st.sidebar.slider("IoU Threshold", 0.10, 1.00, 0.45, 0.05)

st.sidebar.header("🎯 Filter Kategori")
show_helmet = st.sidebar.checkbox("Deteksi Helm Proyek", value=True)
show_no_helmet = st.sidebar.checkbox("Deteksi Pelanggaran Helm", value=True)
show_vest = st.sidebar.checkbox("Deteksi Safety Vest", value=True)
show_no_vest = st.sidebar.checkbox("Deteksi Pelanggaran Vest", value=True)
show_person = st.sidebar.checkbox("Deteksi Pekerja / Person", value=True)
show_other = st.sidebar.checkbox("Deteksi APD Lainnya (Kacamata/Sarung Tangan)", value=False)

st.sidebar.header("🔊 Notifikasi")
enable_sound = st.sidebar.checkbox("Alarm Suara Pelanggaran", value=True)

# Set filter list based on selections
filter_categories = []
if show_helmet: filter_categories.append("Helmet")
if show_no_helmet: filter_categories.append("No-Helmet")
if show_vest: filter_categories.append("Vest")
if show_no_vest: filter_categories.append("No-Vest")
if show_person: filter_categories.append("Person")
if show_other: filter_categories.append("Other")

# Sidebar app info card
st.sidebar.markdown("""
    <div style="background:#1e293b; border:1px solid #334155; border-radius:10px; padding:12px; margin-top:20px; font-size:0.85rem; color:#94a3b8;">
        <strong>Keterangan Warna Box:</strong><br>
        <span style="color:#2ecc71;">●</span> Helm Terdeteksi (Hijau)<br>
        <span style="color:#e74c3c;">●</span> Helm Absen (Merah)<br>
        <span style="color:#3498db;">●</span> Safety Vest Terdeteksi (Biru)<br>
        <span style="color:#e67e22;">●</span> Vest Absen (Oranye)<br>
        <span style="color:#9b59b6;">●</span> Pekerja/Person (Ungu)
    </div>
""", unsafe_allow_html=True)

# Main Application Body
if model is None:
    st.error("Tidak dapat memuat model YOLOv9. Silakan periksa path model dan coba lagi.")
else:
    # Mode selections: Image upload, Video upload, Live Webcam
    tab1, tab2, tab3 = st.tabs(["🖼️ Deteksi Gambar", "🎥 Deteksi Video", "📷 Kamera Live"])
    
    # ------------------ TAB 1: IMAGE INFERENCE ------------------
    with tab1:
        st.markdown("""
            <div class="content-block">
                <h2>🖼️ Upload & Deteksi Gambar</h2>
                <p style="color:#94a3b8; margin:0 0 16px 0;">Upload foto pekerja untuk mendeteksi penggunaan APD.</p>
            </div>
        """, unsafe_allow_html=True)
        
        uploaded_image = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"], key="image_uploader")
        
        if uploaded_image is not None:
            # Display processing spinner
            with st.spinner("Menganalisis gambar dengan YOLOv9..."):
                # Load image
                image = Image.open(uploaded_image)
                image_np = np.array(image)
                
                # Run YOLO inference
                t_start = time.time()
                results = model(image, conf=conf_threshold, iou=iou_threshold, verbose=False)
                inference_time = (time.time() - t_start) * 1000 # ms
                
                boxes = results[0].boxes
                
                # Annotate and count
                annotated_img, summary, counts = draw_detections(
                    image_np, boxes, CLASS_MAPPING, filter_categories
                )
                
                # Safety status determination
                total_violations = counts["no_helmet"] + counts["no_vest"]
                
                # Display Safety Alert Banner
                if total_violations > 0:
                    violation_types = []
                    if counts["no_helmet"] > 0: violation_types.append(f"{counts['no_helmet']} Pekerja tanpa Helm")
                    if counts["no_vest"] > 0: violation_types.append(f"{counts['no_vest']} Pekerja tanpa Vest")
                    
                    st.markdown(f"""
                        <div class="violation-banner">
                            <div class="violation-icon">🚨</div>
                            <div class="violation-details">
                                <h3>BAHAYA: PELANGGARAN K3 TERDETEKSI!</h3>
                                <p>Teridentifikasi: {', '.join(violation_types)}. Mohon segera tindak lanjuti demi keselamatan area proyek!</p>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if enable_sound:
                        trigger_audio_alarm()
                else:
                    st.markdown("""
                        <div class="compliant-banner">
                            <div class="compliant-icon">✅</div>
                            <div class="compliant-details">
                                <h3>STATUS: AREA AMAN & PATUH APD</h3>
                                <p>Seluruh personil terdeteksi menggunakan Helm dan Safety Vest dengan benar.</p>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Metric Cards Display
                st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-card info">
                            <div class="metric-label">👤 Total Pekerja/Person</div>
                            <div class="metric-value">{counts["person"] if counts["person"] > 0 else (counts["helmet"] + counts["no_helmet"])}</div>
                        </div>
                        <div class="metric-card success">
                            <div class="metric-label">🪖 Helm Terdeteksi</div>
                            <div class="metric-value">{counts["helmet"]}</div>
                        </div>
                        <div class="metric-card danger">
                            <div class="metric-label">⚠️ Helm Absen</div>
                            <div class="metric-value">{counts["no_helmet"]}</div>
                        </div>
                        <div class="metric-card success">
                            <div class="metric-label">🦺 Vest Terdeteksi</div>
                            <div class="metric-value">{counts["vest"]}</div>
                        </div>
                        <div class="metric-card danger">
                            <div class="metric-label">⚠️ Vest Absen</div>
                            <div class="metric-value">{counts["no_vest"]}</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Display Images Side-by-Side
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Gambar Asli")
                    st.image(image, use_column_width=True)
                with col2:
                    st.subheader("Hasil Deteksi APD")
                    # Convert BGR back to RGB for streamlit
                    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                    st.image(annotated_rgb, use_column_width=True)
                    
                    # Download button for annotated image
                    annotated_pil = Image.fromarray(annotated_rgb)
                    # Convert to bytes
                    import io
                    buf = io.BytesIO()
                    annotated_pil.save(buf, format="JPEG")
                    byte_im = buf.getvalue()
                    
                    st.download_button(
                        label="💾 Download Hasil Deteksi",
                        data=byte_im,
                        file_name="deteksi_apd_hasil.jpg",
                        mime="image/jpeg"
                    )
                
                # Inference statistics
                st.info(f"⏱️ Waktu inferensi YOLOv9: {inference_time:.1f} ms | Jumlah objek terdeteksi: {len(summary)}")
                
                # Detection breakdown table
                if len(summary) > 0:
                    st.subheader("Detail Objek Terdeteksi")
                    table_data = []
                    for idx, det in enumerate(summary):
                        status = "✅ Patuh" if det["category"] in ["Helmet", "Vest"] else (
                            "❌ Pelanggaran" if det["category"] in ["No-Helmet", "No-Vest"] else "ℹ️ Info"
                        )
                        table_data.append({
                            "No": idx + 1,
                            "Objek/Kategori": det["label"],
                            "Tipe APD": det["category"],
                            "Confidence Score": f"{det['confidence']:.2%}",
                            "Status": status
                        })
                    st.table(table_data)
                    
    # ------------------ TAB 2: VIDEO INFERENCE ------------------
    with tab2:
        st.markdown("""
            <div class="content-block">
                <h2>🎥 Upload & Deteksi Video</h2>
                <p style="color:#94a3b8; margin:0 0 16px 0;">Upload file video (.mp4, .avi, .mov) untuk melakukan deteksi PPE dinamis per-frame.</p>
            </div>
        """, unsafe_allow_html=True)
        
        uploaded_video = st.file_uploader("Pilih video...", type=["mp4", "avi", "mov"], key="video_uploader")
        
        if uploaded_video is not None:
            # Temp file to store the video
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())
            tfile.close()
            
            video_cap = cv2.VideoCapture(tfile.name)
            
            # Placeholders for controls and display
            stop_btn = st.button("⏹️ Hentikan Pemrosesan Video")
            
            col_vid, col_stats = st.columns([2, 1])
            
            with col_vid:
                video_placeholder = st.empty()
            
            with col_stats:
                st.subheader("📊 Monitoring Real-time")
                metrics_placeholder = st.empty()
                alert_placeholder = st.empty()
                
            frame_width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = video_cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            progress_bar = st.progress(0)
            
            frame_idx = 0
            
            # Loop through frames
            while video_cap.isOpened():
                if stop_btn:
                    st.warning("Pemrosesan video dihentikan oleh pengguna.")
                    break
                    
                ret, frame = video_cap.read()
                if not ret:
                    break
                
                # Run YOLO inference
                # Resize if the frame is too large to speed up CPU inference
                if frame_width > 1280:
                    process_frame = cv2.resize(frame, (1280, int(1280 * frame_height / frame_width)))
                else:
                    process_frame = frame.copy()
                    
                # Run inference
                results = model(process_frame, conf=conf_threshold, iou=iou_threshold, verbose=False)
                boxes = results[0].boxes
                
                # Annotate
                annotated_frame, summary, counts = draw_detections(
                    process_frame, boxes, CLASS_MAPPING, filter_categories
                )
                
                # Convert BGR to RGB
                annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                
                # Update Video placeholder
                video_placeholder.image(annotated_rgb, use_column_width=True)
                
                # Safety alerts
                total_violations = counts["no_helmet"] + counts["no_vest"]
                
                # Update alert panel in column
                if total_violations > 0:
                    violation_types = []
                    if counts["no_helmet"] > 0: violation_types.append(f"{counts['no_helmet']} tanpa Helm")
                    if counts["no_vest"] > 0: violation_types.append(f"{counts['no_vest']} tanpa Vest")
                    
                    alert_placeholder.markdown(f"""
                        <div class="violation-banner" style="margin-bottom: 12px; padding: 12px 16px;">
                            <div class="violation-icon" style="font-size:1.5rem;">🚨</div>
                            <div class="violation-details">
                                <h4 style="color:#fca5a5; margin:0; font-size:1rem;">PELANGGARAN K3 DETECTED</h4>
                                <p style="font-size:0.85rem; margin:2px 0 0 0;">{', '.join(violation_types)}</p>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Play sound occasionally (every few frames if violations persist)
                    if enable_sound and frame_idx % 30 == 0:
                        trigger_audio_alarm()
                else:
                    alert_placeholder.markdown("""
                        <div class="compliant-banner" style="margin-bottom: 12px; padding: 12px 16px;">
                            <div class="compliant-icon" style="font-size:1.5rem;">✅</div>
                            <div class="compliant-details">
                                <h4 style="color:#a7f3d0; margin:0; font-size:1rem;">AREA AMAN</h4>
                                <p style="font-size:0.85rem; margin:2px 0 0 0;">Kepatuhan APD Terjaga.</p>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Update KPI metrics in column
                metrics_placeholder.markdown(f"""
                    <div style="display:flex; flex-direction:column; gap: 8px;">
                        <div style="background:#1e293b; border-left:4px solid #3b82f6; border-radius:6px; padding:8px 12px; display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.85rem; color:#94a3b8;">Total Pekerja</span>
                            <span style="font-size:1.2rem; font-weight:700; color:#f8fafc;">{counts["person"] if counts["person"] > 0 else (counts["helmet"] + counts["no_helmet"])}</span>
                        </div>
                        <div style="background:#1e293b; border-left:4px solid #10b981; border-radius:6px; padding:8px 12px; display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.85rem; color:#94a3b8;">Helm Terdeteksi</span>
                            <span style="font-size:1.2rem; font-weight:700; color:#f8fafc;">{counts["helmet"]}</span>
                        </div>
                        <div style="background:#1e293b; border-left:4px solid #ef4444; border-radius:6px; padding:8px 12px; display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.85rem; color:#94a3b8;">Pelanggaran Helm</span>
                            <span style="font-size:1.2rem; font-weight:700; color:#ef4444;">{counts["no_helmet"]}</span>
                        </div>
                        <div style="background:#1e293b; border-left:4px solid #3498db; border-radius:6px; padding:8px 12px; display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.85rem; color:#94a3b8;">Vest Terdeteksi</span>
                            <span style="font-size:1.2rem; font-weight:700; color:#f8fafc;">{counts["vest"]}</span>
                        </div>
                        <div style="background:#1e293b; border-left:4px solid #e67e22; border-radius:6px; padding:8px 12px; display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.85rem; color:#94a3b8;">Pelanggaran Vest</span>
                            <span style="font-size:1.2rem; font-weight:700; color:#e67e22;">{counts["no_vest"]}</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Update progress
                frame_idx += 1
                progress_bar.progress(min(frame_idx / total_frames, 1.0))
                
            video_cap.release()
            st.success("Pemrosesan video selesai!")
            
            # Clean up temp file
            try:
                os.unlink(tfile.name)
            except Exception:
                pass
                
    # ------------------ TAB 3: LIVE CAMERA ------------------
    with tab3:
        st.markdown("""
            <div class="content-block">
                <h2>📷 Kamera Webcam Real-time</h2>
                <p style="color:#94a3b8; margin:0 0 16px 0;">Gunakan modul kamera perangkat Anda untuk mengambil snapshot pekerja dan mendeteksi APD secara instan.</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Native Streamlit camera input widget
        camera_image = st.camera_input("Ambil Foto Pekerja")
        
        if camera_image is not None:
            with st.spinner("Menganalisis snapshot kamera..."):
                # Load image
                image = Image.open(camera_image)
                image_np = np.array(image)
                
                # Inference
                t_start = time.time()
                results = model(image, conf=conf_threshold, iou=iou_threshold, verbose=False)
                inference_time = (time.time() - t_start) * 1000 # ms
                
                boxes = results[0].boxes
                
                # Annotate
                annotated_img, summary, counts = draw_detections(
                    image_np, boxes, CLASS_MAPPING, filter_categories
                )
                
                total_violations = counts["no_helmet"] + counts["no_vest"]
                
                # Warnings / Compliance display
                if total_violations > 0:
                    violation_types = []
                    if counts["no_helmet"] > 0: violation_types.append(f"{counts['no_helmet']} Pekerja tanpa Helm")
                    if counts["no_vest"] > 0: violation_types.append(f"{counts['no_vest']} Pekerja tanpa Vest")
                    
                    st.markdown(f"""
                        <div class="violation-banner">
                            <div class="violation-icon">🚨</div>
                            <div class="violation-details">
                                <h3>BAHAYA: SNAPSHOT KAMERA MENUNJUKKAN PELANGGARAN!</h3>
                                <p>Terdeteksi: {', '.join(violation_types)}. Harap ingatkan pekerja untuk memakai APD mereka!</p>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if enable_sound:
                        trigger_audio_alarm()
                else:
                    st.markdown("""
                        <div class="compliant-banner">
                            <div class="compliant-icon">✅</div>
                            <div class="compliant-details">
                                <h3>STATUS KEPATUHAN: PATUH APD</h3>
                                <p>Pekerja pada snapshot kamera mematuhi aturan APD dengan benar.</p>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                # Metrics
                st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-card info">
                            <div class="metric-label">👤 Total Pekerja/Person</div>
                            <div class="metric-value">{counts["person"] if counts["person"] > 0 else (counts["helmet"] + counts["no_helmet"])}</div>
                        </div>
                        <div class="metric-card success">
                            <div class="metric-label">🪖 Helm Terdeteksi</div>
                            <div class="metric-value">{counts["helmet"]}</div>
                        </div>
                        <div class="metric-card danger">
                            <div class="metric-label">⚠️ Helm Absen</div>
                            <div class="metric-value">{counts["no_helmet"]}</div>
                        </div>
                        <div class="metric-card success">
                            <div class="metric-label">🦺 Vest Terdeteksi</div>
                            <div class="metric-value">{counts["vest"]}</div>
                        </div>
                        <div class="metric-card danger">
                            <div class="metric-label">⚠️ Vest Absen</div>
                            <div class="metric-value">{counts["no_vest"]}</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Image showing Bounding boxes side-by-side or singular
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Snapshot Asli")
                    st.image(image, use_column_width=True)
                with col2:
                    st.subheader("Analisis Deteksi APD")
                    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                    st.image(annotated_rgb, use_column_width=True)
                    
                    # Download button
                    annotated_pil = Image.fromarray(annotated_rgb)
                    import io
                    buf = io.BytesIO()
                    annotated_pil.save(buf, format="JPEG")
                    byte_im = buf.getvalue()
                    
                    st.download_button(
                        label="💾 Download Snapshot Hasil Deteksi",
                        data=byte_im,
                        file_name="deteksi_kamera_hasil.jpg",
                        mime="image/jpeg"
                    )
                
                st.info(f"⏱️ Waktu inferensi YOLOv9: {inference_time:.1f} ms | Jumlah objek terdeteksi: {len(summary)}")
                
                # Detailed breakdown table
                if len(summary) > 0:
                    st.subheader("Detail Objek Snapshot")
                    table_data = []
                    for idx, det in enumerate(summary):
                        status = "✅ Patuh" if det["category"] in ["Helmet", "Vest"] else (
                            "❌ Pelanggaran" if det["category"] in ["No-Helmet", "No-Vest"] else "ℹ️ Info"
                        )
                        table_data.append({
                            "No": idx + 1,
                            "Objek/Kategori": det["label"],
                            "Tipe APD": det["category"],
                            "Confidence Score": f"{det['confidence']:.2%}",
                            "Status": status
                        })
                    st.table(table_data)
