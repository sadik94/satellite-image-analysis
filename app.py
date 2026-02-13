import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
import folium
from streamlit_folium import folium_static
import rasterio
from rasterio.plot import show
import geopandas as gpd
from datetime import datetime
import os
from image_analysis import SatelliteImageAnalyzer, highlight_vegetation
import io
import matplotlib.pyplot as plt
import plotly.express as px

# Initialize the analyzer
analyzer = SatelliteImageAnalyzer()

# Set page configuration
st.set_page_config(
    page_title="Satellite Image Analysis",
    page_icon="🛰️",
    layout="wide"
)

# --- Sidebar ---
st.sidebar.markdown("""
### About
**Remote Sensing Analysis Platform**

This platform provides advanced analysis of satellite imagery using state-of-the-art Computer Vision and Machine Learning techniques.

**Key Features:**
- 🛰️ Multi-band satellite image analysis
- 💧 Water bodies detection and analysis
- 🏙️ Settlement and urban area detection
- 🌿 Vegetation coverage assessment
- 🗺️ Land use classification

**Supported Formats:**
- GeoTIFF (.tif, .tiff)
- JPEG (.jpg)
- PNG (.png)

**Image Requirements:**
- Minimum 3 bands (RGB)
- WGS 84 coordinate system
- Recommended resolution: 1498x2046 pixels
""")

st.sidebar.markdown("---")

# Analysis Options
type_options = ["Settlements", "Water Bodies", "Vegetation", "Land Use"]
selected_feature = st.sidebar.selectbox("Select Feature Type", type_options, index=0)

# --- Main Area ---
st.markdown("""
# Remote Sensing Analysis Platform
This platform provides advanced spatial analysis of satellite imagery using Computer Vision and Large Language Models. Upload your imagery to begin analysis.
""")

# File uploader
uploaded_file = st.file_uploader(
    "Upload satellite image",
    type=["tif", "tiff", "jpg", "jpeg", "png"],
    help="Limit 200MB per file • TIF, TIFF, JPG, PNG, JPEG"
)

if uploaded_file:
    image = Image.open(uploaded_file)
    st.markdown("**Select visualization type:**")
    vis_type = st.radio(
        "",
        ["True Color (RGB)", "False Color (NIR)", "NDVI Map", "Single Band"],
        horizontal=True,
        index=0,
        label_visibility="collapsed"
    )
    # Visualization logic
    if vis_type == "True Color (RGB)":
        display_img = image
        st.image(display_img, use_column_width=True)
    elif vis_type == "False Color (NIR)":
        display_img = analyzer.false_color(image)
        st.image(display_img, use_column_width=True)
    elif vis_type == "NDVI Map":
        display_img = analyzer.ndvi_map(image)
        st.image(display_img, use_column_width=True)
    elif vis_type == "Single Band":
        display_img = analyzer.single_band(image)
        st.image(display_img, use_column_width=True)

    # --- Analysis Results ---
    st.markdown("## Analysis Results")
    st.markdown(
        '<span style="background-color:#e6f0ff; color:#003366; padding:4px 12px; border-radius:8px; font-size:16px; display: block;">Query Type: spatial analysis</span>',
        unsafe_allow_html=True
    )

    # Always call the analysis function first
    landuse_map, land_mask, landuse_percent, detected_water_bodies_map, water_mask_from_analysis = analyzer.land_use_analysis(image)

    # Real analysis
    if selected_feature == "Settlements":
        st.markdown(f"### {selected_feature} Analysis Results")

        settlement_map, settlement_mask = analyzer.detect_settlements(image)

        col1, col2 = st.columns([1, 1])

        with col1:
            # Calculate settlement percentage
            settlement_array = np.array(settlement_mask)
            settlement_pixels = np.sum(settlement_array == 255)
            total_pixels = settlement_array.size
            settlement_percentage = round((settlement_pixels / total_pixels) * 100, 1) if total_pixels > 0 else 0

            st.markdown(f"<span style='font-size:1.2em;'>Settlement Area Percentage : <b>{settlement_percentage}%</b></span>", unsafe_allow_html=True)

        with col2:
            st.markdown("<h5 style='margin-bottom: 0px;'>Settlement Map (in Red)</h5>", unsafe_allow_html=True)
            # Initialize with a blank image as a guaranteed fallback
            settlement_map_resized = Image.new('RGB', (620, 370), (0, 0, 0))
            if settlement_map is not None:
                try:
                    settlement_map_resized = settlement_map.resize((620, 370))
                except Exception as e:
                    print(f"Error resizing settlement_map: {e}")

            st.image(settlement_map_resized, caption="Settlement Map", use_column_width=False)

            st.markdown("<h5 style='margin-bottom: 0px;'>Settlement Mask</h5>", unsafe_allow_html=True)
            # Initialize with a blank mask as a guaranteed fallback
            settlement_mask_resized = Image.new('L', (620, 370), 0)
            if settlement_mask is not None:
                try:
                    settlement_mask_raw = Image.fromarray(settlement_mask)
                    settlement_mask_resized = settlement_mask_raw.resize((620, 370))
                except Exception as e:
                    print(f"Error resizing settlement_mask: {e}")

            st.image(settlement_mask_resized, caption="Settlement Mask", use_column_width=False)

    elif selected_feature == "Land Use":
        st.markdown("### Land Use Analysis Results")
        feature_color = {
            "Settlements": (128, 128, 128),
            "Water Bodies": (0, 0, 255),
            "Vegetation": (0, 255, 0),
            "Land Use": (255, 255, 255)
        }
        mask_np = np.array(landuse_map)
        color = feature_color[selected_feature]
        feature_mask = np.all(mask_np == color, axis=-1).astype(np.uint8) * 255
        feature_mask_img = Image.fromarray(feature_mask)
        map_highlight = np.array(image.convert('RGB')).copy()
        gray = np.dot(map_highlight[...,:3], [0.299, 0.587, 0.114]).astype(np.uint8)
        map_highlight[feature_mask == 0] = np.stack([gray, gray, gray], axis=-1)[feature_mask == 0]
        map_highlight_img = Image.fromarray(map_highlight)
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**Land Use Distribution**")
            for k, v in landuse_percent.items():
                st.markdown(f"{k} <b>{v}%</b>", unsafe_allow_html=True)
        with col2:
            st.markdown("Land Use Classification")
            landuse_map_resized = landuse_map.resize((620, 370))
            st.image(landuse_map_resized, caption="Land Use Map", use_column_width=False)
            st.markdown("Land Areas (Non-water)")
            land_mask_resized = land_mask.resize((620, 370))
            st.image(land_mask_resized, caption="Land Mask", use_column_width=False)

        # Optional: Download button
        buf = io.BytesIO()
        feature_mask_img.save(buf, format='PNG')
        st.download_button(
            label=f"Download {selected_feature} Mask",
            data=buf.getvalue(),
            file_name=f"{selected_feature.lower().replace(' ', '_')}_mask.png",
            mime="image/png"
        )
    elif selected_feature == "Water Bodies":
        # Use the water_mask returned from land_use_analysis
        water_mask = np.array(water_mask_from_analysis)

        # Display the image that already has blue highlights from detect_water_bodies
        result_img = Image.fromarray(detected_water_bodies_map)

        col1, col2 = st.columns([1, 2]) # Adjust column ratios if needed

        with col1:
            st.markdown("### Water Bodies Area Percentage")
            percent = landuse_percent["Water"]
            st.markdown(f"<span style='font-size:1.2em'><b>{percent}%</b></span>", unsafe_allow_html=True)
        with col2:
            st.markdown("<h5 style='margin-bottom: 0px;'>Detected Water Bodies (in Blue)</h5>", unsafe_allow_html=True)
            result_img_resized = result_img.resize((620, 370))
            st.image(result_img_resized, caption="Detected Water Bodies (in Blue)", use_column_width=False)
            st.markdown("<h5 style='margin-bottom: 0px;'>Water Bodies Mask</h5>", unsafe_allow_html=True)
            water_mask_img = Image.fromarray(water_mask)
            water_mask_resized = water_mask_img.resize((620, 370))
            st.image(water_mask_resized, caption="Water Bodies Mask", use_column_width=False)
    elif selected_feature == "Vegetation":
        st.markdown(f"### {selected_feature} Analysis Results")

        # Assuming you have highlight_vegetation returning both map and mask
        veg_map, veg_mask_img = highlight_vegetation(image)

        col1, col2 = st.columns([1, 1]) # Adjust column ratios if needed

        with col1:
            # Calculate vegetation percentage
            # You need to pass the mask to calculate the percentage
            veg_array = np.array(veg_mask_img)
            # Count white pixels (vegetation)
            veg_pixels = np.sum(veg_array == 255)
            total_pixels = veg_array.size
            veg_percentage = round((veg_pixels / total_pixels) * 100, 1) if total_pixels > 0 else 0

            st.markdown(f"<span style='font-size:1.2em;'>Vegetation Area Percentage : <b>{veg_percentage}%</b></span>", unsafe_allow_html=True)

        with col2:
            st.markdown("<h5 style='margin-bottom: 0px;'>Vegetation Map</h5>", unsafe_allow_html=True)
            veg_map_resized = veg_map.resize((620, 370))
            st.image(veg_map_resized, caption="Vegetation Map", use_column_width=False)
            st.markdown("<h5 style='margin-bottom: 0px;'>Vegetation Mask</h5>", unsafe_allow_html=True)
            veg_mask_img_resized = veg_mask_img.resize((620, 370))
            st.image(veg_mask_img_resized, caption="Vegetation Mask", use_column_width=False)
    else:
        # Feature-specific analysis (as before)
        feature_color = {
            "Settlements": (128, 128, 128),
            "Water Bodies": (0, 0, 255),
            "Vegetation": (0, 255, 0),
            "Land Use": (255, 255, 255)
        }
        mask_np = np.array(landuse_map)
        color = feature_color[selected_feature]
        feature_mask = np.all(mask_np == color, axis=-1).astype(np.uint8) * 255
        feature_mask_img = Image.fromarray(feature_mask)
        map_highlight = np.array(image.convert('RGB')).copy()
        gray = np.dot(map_highlight[...,:3], [0.299, 0.587, 0.114]).astype(np.uint8)
        map_highlight[feature_mask == 0] = np.stack([gray, gray, gray], axis=-1)[feature_mask == 0]
        map_highlight_img = Image.fromarray(map_highlight)
        # For Water Bodies, Vegetation, etc.
        percent_key = selected_feature.replace("Water Bodies", "Water")
        percent = landuse_percent[percent_key]
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**{selected_feature} Map**")
            map_highlight_img_resized = map_highlight_img.resize((620, 370))
            st.image(map_highlight_img_resized, caption=f"{selected_feature} Map", use_column_width=False)
        with col2:
            st.markdown("**Mask**")
            feature_mask_img_resized = feature_mask_img.resize((620, 370))
            st.image(feature_mask_img_resized, caption=f"{selected_feature} Mask", use_column_width=False)
        st.markdown(f"**{selected_feature} Area Percentage:** {percent}%")
else:
    st.markdown(
        "<div style='text-align:center; margin-top:1em;'>Developed for NRSC Geoportals Integration</div>",
        unsafe_allow_html=True
    )

# Footer
st.markdown("---")

def show_ndvi_colorbar():
    fig, ax = plt.subplots(figsize=(5, 0.5))
    cmap = plt.get_cmap('turbo')
    norm = plt.Normalize(vmin=-1, vmax=1)
    cb1 = plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax, orientation='horizontal'
    )
    cb1.set_label('NDVI')
    st.pyplot(fig) 