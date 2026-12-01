import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import cv2
import io

from PIL import Image
from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="INVERTA | Film Restoration",
    page_icon="🎞️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "inverta_unet_best.pth"

DEVICE = torch.device("cpu")


# ==========================================
# U-NET ARCHITECTURE
# Exact architecture from 03_model.ipynb
# ==========================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()

        self.enc1 = DoubleConv(in_channels, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)

        self.pool = nn.MaxPool2d(kernel_size=2)

        self.bottleneck = DoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        self.final = nn.Conv2d(32, out_channels, kernel_size=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        output = self.final(d1)

        return self.sigmoid(output)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = UNet(
        in_channels=3,
        out_channels=3
    ).to(DEVICE)

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )

    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    elif "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)

    model.eval()

    return model


# ==========================================
# RESIZE AND PAD IMAGE
# ==========================================

def resize_and_pad(image, target_size=256):

    height, width = image.shape[:2]

    scale = min(
        target_size / width,
        target_size / height
    )

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    if scale < 1:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_CUBIC

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    pad_width = target_size - new_width
    pad_height = target_size - new_height

    left = pad_width // 2
    right = pad_width - left

    top = pad_height // 2
    bottom = pad_height - top

    border_type = (
        cv2.BORDER_REFLECT_101
        if new_width > 1 and new_height > 1
        else cv2.BORDER_REPLICATE
    )

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        border_type
    )

    padding_info = {
        "top": top,
        "left": left,
        "height": new_height,
        "width": new_width,
        "original_height": height,
        "original_width": width
    }

    return padded, padding_info


# ==========================================
# RESTORE IMAGE
# ==========================================

def restore_image(image, model):

    original = np.array(image.convert("RGB"))

    # Resize and pad
    processed, info = resize_and_pad(original)

    # Normalize: 0-255 to 0-1
    processed = processed.astype(np.float32) / 255.0

    # HWC to CHW
    tensor = torch.from_numpy(
        processed.transpose(2, 0, 1)
    ).unsqueeze(0).to(DEVICE)

    # Model prediction
    with torch.no_grad():
        prediction = model(tensor)

    # CHW to HWC
    output = prediction.squeeze(0).cpu().numpy()
    output = output.transpose(1, 2, 0)

    # Normalize output to image pixel range
    output = np.clip(output * 255.0, 0, 255).astype(np.uint8)

    # Remove padding
    top = info["top"]
    left = info["left"]
    height = info["height"]
    width = info["width"]

    output = output[
        top:top + height,
        left:left + width
    ]

    # Restore original dimensions
    output = cv2.resize(
        output,
        (
            info["original_width"],
            info["original_height"]
        ),
        interpolation=cv2.INTER_CUBIC
    )

    return Image.fromarray(output)


# ==========================================
# CUSTOM CSS — DARKROOM THEME
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background-color: #11100F;
    color: #F3E9DC;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1250px;
}

#MainMenu, footer {
    visibility: hidden;
}

.brand {
    font-family: 'Playfair Display', serif;
    font-size: 42px;
    font-weight: 700;
    letter-spacing: 5px;
    color: #E78A43;
}

.brand-subtitle {
    color: #A69A8D;
    font-size: 11px;
    letter-spacing: 4px;
    margin-top: -8px;
}

.top-line {
    border-bottom: 1px solid #302923;
    margin: 25px 0 45px 0;
}

.hero-label {
    color: #E78A43;
    letter-spacing: 3px;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 15px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(38px, 5vw, 62px);
    line-height: 1.15;
    color: #F3E9DC;
    margin-bottom: 18px;
}

.hero-description {
    color: #A69A8D;
    font-size: 15px;
    line-height: 1.8;
    max-width: 650px;
}

.orange {
    color: #E78A43;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    color: #F3E9DC;
    margin-bottom: 8px;
}

.section-description {
    color: #93877B;
    font-size: 13px;
    margin-bottom: 22px;
}

[data-testid="stFileUploader"] {
    background: #1B1917;
    border: 1px dashed #755034;
    border-radius: 14px;
    padding: 20px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] button {
    background: #E78A43 !important;
    color: #17110D !important;
    border: none !important;
    border-radius: 7px !important;
    font-weight: 700 !important;
}

.stButton > button,
.stDownloadButton > button {
    background: #E78A43;
    color: #17110D;
    border: none;
    border-radius: 8px;
    padding: 12px 24px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #F2A365;
    color: #17110D;
    border: none;
}

.info-box {
    background: #1B1917;
    border-left: 3px solid #E78A43;
    padding: 17px 20px;
    border-radius: 5px;
    color: #B8AA9B;
    font-size: 13px;
    line-height: 1.7;
}

.footer {
    border-top: 1px solid #302923;
    margin-top: 65px;
    padding-top: 25px;
    color: #766C62;
    font-size: 12px;
    text-align: center;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="brand">INVERTA<span class="orange">.</span></div>
<div class="brand-subtitle">THE ART OF FILM RESTORATION</div>
<div class="top-line"></div>
""", unsafe_allow_html=True)


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero-label">AI-POWERED IMAGE RESTORATION</div>

<div class="hero-title">
    Bring your negatives<br>
    back to <span class="orange">life.</span>
</div>

<div class="hero-description">
    Transform your film negatives into positive images.
    Upload your image, experience the restoration process,
    and rediscover the moments hidden in your photographs.
</div>
""", unsafe_allow_html=True)

st.write("")
st.write("")


# ==========================================
# UPLOAD SECTION
# ==========================================

st.markdown(
    '<div class="section-title">01. Your photograph</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">Select a film-negative image to get started.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload your film negative",
    type=["jpg", "jpeg", "png", "webp"]
)

st.write("")


# ==========================================
# IMAGE PREVIEW AND RESTORATION
# ==========================================

if uploaded_file is not None:

    try:

        original_image = Image.open(uploaded_file).convert("RGB")

        st.markdown(
            '<div class="section-title">02. Image preview</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">Your uploaded photograph.</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown(
                '<div class="orange">ORIGINAL NEGATIVE</div>',
                unsafe_allow_html=True
            )
            st.image(
                original_image,
                use_container_width=True
            )

        with col2:
            st.markdown(
                '<div class="orange">RESTORED POSITIVE</div>',
                unsafe_allow_html=True
            )

            if "restored_image" in st.session_state:
                st.image(
                    st.session_state["restored_image"],
                    use_container_width=True
                )
            else:
                st.info(
                    "Your restored photograph will appear here."
                )

        st.write("")

        st.markdown(
            '<div class="section-title">03. Restoration</div>',
            unsafe_allow_html=True
        )

        if st.button(
            "✦  Restore My Photograph",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "INVERTA is restoring your photograph..."
                ):

                    model = load_model()

                    restored = restore_image(
                        original_image,
                        model
                    )

                    st.session_state["restored_image"] = restored

                st.success("Your photograph has been restored!")

                st.rerun()

            except Exception as error:
                st.error(f"Restoration failed: {error}")

        # Download restored image

        if "restored_image" in st.session_state:

            st.write("")

            buffer = io.BytesIO()

            st.session_state["restored_image"].save(
                buffer,
                format="PNG"
            )

            st.download_button(
                label="Download Restored Image",
                data=buffer.getvalue(),
                file_name="inverta_restored.png",
                mime="image/png",
                use_container_width=True
            )

        st.write("")

        st.markdown("""
        <div class="info-box">
            <b>Powered by INVERTA U-Net.</b><br>
            Your image is processed locally using your trained
            PyTorch model. No external API is required.
        </div>
        """, unsafe_allow_html=True)

    except Exception as error:
        st.error(f"Unable to process image: {error}")


else:

    st.info(
        "Upload a film-negative image to begin your restoration."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    INVERTA © 2026 &nbsp; | &nbsp;
    REIMAGINING THE PAST, ONE FRAME AT A TIME.
</div>
""", unsafe_allow_html=True)