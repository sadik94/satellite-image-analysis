import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
import rasterio
from rasterio.plot import show
import geopandas as gpd
import streamlit as st
import matplotlib.pyplot as plt
import io
import matplotlib.colors as mcolors

class SatelliteImageAnalyzer:
    def __init__(self):
        # Initialize models and processors
        self.water_model = None
        self.vegetation_model = None
        self.urban_model = None
        self.initialize_models()
    
    def initialize_models(self):
        """Initialize the required models for analysis"""
        try:
            # Initialize models (placeholder for actual model loading)
            self.water_model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-50")
            self.vegetation_model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-50")
            self.urban_model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-50")
        except Exception as e:
            print(f"Error initializing models: {e}")
    
    def detect_water_bodies(self, image):
        """Detect water bodies in the satellite image using NDWI."""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to HSV color space for blue/dark blue water detection
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        # Define HSV ranges for blue and dark blue water
        # Hue for blue is typically around 90-130. We'll use a slightly broader range.
        # Saturation and Value are adjusted to capture varying shades of blue water.
        lower_blue_hsv_water = np.array([85, 10, 10])   # Min H=85 (blueish), S=10, V=10
        upper_blue_hsv_water = np.array([135, 100, 150]) # Max H=135 (blueish), S=100, V=150
        blue_hsv_water_mask = cv2.inRange(hsv, lower_blue_hsv_water, upper_blue_hsv_water)

        # Define RGB range for black water (very low intensity across all channels)
        # Using RGB for black water can be more precise than HSV for near-zero values
        lower_black_water = np.array([0, 0, 0])
        upper_black_water = np.array([15, 15, 15]) # Max R, G, B values for very dark/black, made stricter
        black_rgb_water_mask = cv2.inRange(image, lower_black_water, upper_black_water)

        # Combine the HSV blue water mask and the RGB black water mask
        water_mask = cv2.bitwise_or(blue_hsv_water_mask, black_rgb_water_mask)
        
        # Apply morphological operations to clean up the mask
        close_kernel = np.ones((7,7), np.uint8) # Fills larger gaps
        open_kernel = np.ones((9,9), np.uint8)  # Removes small, scattered noise

        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, close_kernel)
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_OPEN, open_kernel)
        
        # Ensure water_mask is a 2D array of uint8 before returning
        water_mask = water_mask.astype(np.uint8)
        
        print(f"DEBUG: water_mask sum after morphology: {np.sum(water_mask > 0)}")
        print(f"DEBUG: water_mask shape after morphology: {water_mask.shape}")

        # Create output image with water bodies highlighted in blue (RGB format for PIL display)
        output = image.copy()
        output[water_mask > 0] = [0, 0, 255] # Blue color for water bodies (RGB format)
        
        return output, water_mask.copy()
    
    def detect_vegetation(self, image):
        """Detect vegetation in the satellite image"""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to HSV color space
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Vegetation (green)
        veg_mask = cv2.inRange(hsv, (35, 50, 50), (85, 255, 255))
        
        # Find contours
        contours, _ = cv2.findContours(veg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create output image with vegetation highlighted
        output = image.copy()
        cv2.drawContours(output, contours, -1, (0, 255, 0), 2)
        
        return output, len(contours)
    
    def detect_urban_areas(self, image):
        """Detect urban areas in the satellite image"""
        # Ensure image is a 3-channel (RGB) NumPy array
        if isinstance(image, Image.Image):
            image = np.array(image.convert('RGB'))
        elif image.ndim == 2: # if grayscale, convert to RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4: # if RGBA, convert to RGB
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Add a check for empty or invalid image array
        if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
            # Return a blank image and an empty mask if the image is invalid
            blank_image = np.zeros((420, 710, 3), dtype=np.uint8) # Adjusted to target size
            blank_mask = np.zeros((420, 710), dtype=np.uint8) # Adjusted to target size
            return blank_image, blank_mask

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply Otsu's thresholding
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Apply morphological operations with refined kernels
        close_kernel = np.ones((7,7), np.uint8)
        open_kernel = np.ones((9,9), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_kernel)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create output image with urban areas highlighted
        output = image.copy()
        cv2.drawContours(output, contours, -1, (255, 0, 0), 2)

        # Ensure output is a valid NumPy array before returning
        if output.size == 0 or output.shape[0] == 0 or output.shape[1] == 0:
            output = np.zeros((420, 710, 3), dtype=np.uint8) # Fallback to a blank image of target size

        return output, thresh
    
    def perform_land_use_classification(self, image):
        """Perform land use classification"""
        # Placeholder for actual land use classification
        # This would typically use a trained model for classification
        return image
    
    def detect_change(self, image1, image2):
        """Detect changes between two temporal images"""
        if isinstance(image1, Image.Image):
            image1 = np.array(image1)
        if isinstance(image2, Image.Image):
            image2 = np.array(image2)
        
        # Convert to grayscale
        gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)
        
        # Calculate difference
        diff = cv2.absdiff(gray1, gray2)
        
        # Apply threshold
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations
        kernel = np.ones((5,5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return thresh

    def land_use_analysis(self, image):
        # Convert to numpy array
        img = np.array(image.convert('RGB'))

        # Get water mask from detect_water_bodies function
        output, water_mask = self.detect_water_bodies(Image.fromarray(img))

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        # Vegetation (green)
        veg_mask = cv2.inRange(hsv, (35, 50, 50), (85, 255, 255))
        # Built-up (gray/white)
        builtup_mask = cv2.inRange(hsv, (0, 0, 180), (180, 50, 255))
        # Bare land (yellow/brown)
        bare_mask = cv2.inRange(hsv, (10, 50, 50), (35, 255, 255))
        # Others
        combined_classified_mask = (water_mask | veg_mask | builtup_mask | bare_mask)
        # Color map
        color_map = np.zeros_like(img)
        color_map[water_mask > 0] = [0, 0, 255]      # Blue (RGB)
        color_map[veg_mask > 0] = [0, 255, 0]        # Green
        color_map[builtup_mask > 0] = [128, 128, 128]# Gray
        color_map[bare_mask > 0] = [210, 180, 140]   # Tan
        # Land mask (non-water)
        land_mask = 255 - water_mask # Invert water mask to get land mask
        # Percentages
        total = img.shape[0] * img.shape[1]
        landuse_percent = {
            "Water": round(np.sum(water_mask > 0) / total * 100, 1),
            "Vegetation": round(np.sum(veg_mask > 0) / total * 100, 1),
            "Built-up": round(np.sum(builtup_mask > 0) / total * 100, 1),
            "Bare Land": round(np.sum(bare_mask > 0) / total * 100, 1),
        }

        print(f"DEBUG: landuse_percent: {landuse_percent}")

        # Ensure water_mask is a 2D array of uint8 before returning
        water_mask = water_mask.astype(np.uint8)
        return Image.fromarray(color_map), Image.fromarray(land_mask), landuse_percent, output, Image.fromarray(water_mask)

    def ndvi_map(self, image):
        """Generate an NDVI map with a color bar."""
        # Try to handle both multi-band (e.g., GeoTIFF) and RGB images
        img = np.array(image)
        if img.ndim == 3 and img.shape[2] >= 4:
            # Multi-band image: assume band order is (R, G, B, NIR)
            red = img[..., 0].astype(float)
            nir = img[..., 3].astype(float)
        elif img.ndim == 3 and img.shape[2] == 3:
            # RGB image: fallback to using Green as fake NIR (not true NDVI)
            red = img[..., 0].astype(float)
            nir = img[..., 1].astype(float)
        elif img.ndim == 2:
            # Single band (grayscale), cannot compute NDVI
            ndvi = np.zeros_like(img, dtype=float)
            red = nir = img.astype(float)
        else:
            # Unknown format, fallback
            ndvi = np.zeros_like(img[..., 0], dtype=float)
            red = nir = img[..., 0].astype(float)

        # Calculate NDVI, add epsilon to prevent division by zero, and clip values
        ndvi = np.clip((nir - red) / (nir + red + 1e-5), -1, 1)

        # Normalize NDVI to 0-1 for colormap application
        ndvi_min = ndvi.min()
        ndvi_max = ndvi.max()
        if ndvi_max == ndvi_min:
            ndvi_stretched = np.zeros_like(ndvi) # All values are the same
        else:
            ndvi_stretched = (ndvi - ndvi_min) / (ndvi_max - ndvi_min)
        
        # After calculating ndvi_stretched
        water_mask = ndvi < 0.1  # or ndvi < 0 for stricter water masking

        # Create an RGB image from the colormap
        cmap = plt.get_cmap('RdYlGn')
        ndvi_rgb = cmap(ndvi_stretched)[..., :3]  # Drop alpha channel

        # Set water pixels to blue
        ndvi_rgb[water_mask] = [0, 0, 1]  # RGB for blue

        # Create a matplotlib figure and axes for the NDVI map and color bar
        fig, ax = plt.subplots(figsize=(10, 8)) # Adjust figure size as needed
        im = ax.imshow(ndvi_rgb)
        
        # Add color bar
        cbar = fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
        cbar.set_label('NDVI Value', rotation=270, labelpad=15)
        
        # Set titles and remove ticks
        ax.set_title('Normalized Difference Vegetation Index (NDVI) Map')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Convert matplotlib figure to PIL Image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        plt.close(fig) # Close the figure to free memory
        buf.seek(0)
        ndvi_pil = Image.open(buf)
        
        return ndvi_pil

    def false_color(self, image):
        # Swap R and G for demo
        img = np.array(image.convert('RGB'))
        false_img = img.copy()
        false_img[..., 0], false_img[..., 1] = img[..., 1], img[..., 0]
        return Image.fromarray(false_img)

    def single_band(self, image):
        img = np.array(image.convert('L'))
        return Image.fromarray(img)

    def download_mask(self, mask):
        # Convert mask to bytes
        mask_bytes = mask.tobytes()
        # Create a download button
        st.download_button("Download Mask", data=mask_bytes, file_name="mask.png")

    def detect_settlements(self, image):
        """Detect urban areas/settlements in the satellite image"""
        if isinstance(image, Image.Image):
            image = np.array(image.convert('RGB')) # Ensure image is RGB
        
        # Reuse the urban area detection logic, passing the NumPy array directly
        urban_overlay_img, urban_mask = self.detect_urban_areas(image) # detect_urban_areas returns overlay and mask
        
        # Ensure urban_overlay_img is a valid NumPy array and is uint8 before converting to PIL Image
        if not (isinstance(urban_overlay_img, np.ndarray) and 
                urban_overlay_img.ndim >= 2 and 
                urban_overlay_img.shape[0] > 0 and 
                urban_overlay_img.shape[1] > 0 and 
                urban_overlay_img.dtype == np.uint8):
            # Fallback if detect_urban_areas returns an invalid image
            blank_image_pil = Image.new('RGB', (710, 420), (0, 0, 0)) # Adjusted to target size
            blank_mask = np.zeros((420, 710), dtype=np.uint8) # Adjusted to target size
            return blank_image_pil, blank_mask

        # Ensure the mask is binary (0 or 255) and uint8
        settlement_mask = (urban_mask > 0).astype(np.uint8) * 255
        
        try:
            # Ensure urban_overlay_img is uint8 and contiguous for PIL conversion
            urban_overlay_img_processed = urban_overlay_img.astype(np.uint8).copy()
            settlement_map_pil = Image.fromarray(urban_overlay_img_processed)
        except Exception as e:
            # Fallback if Image.fromarray fails for any reason
            print(f"Error converting urban_overlay_img to PIL Image: {e}")
            settlement_map_pil = Image.new('RGB', (710, 420), (0, 0, 0)) # Adjusted to target size
            # Ensure settlement_mask is also correctly sized if there's an error
            settlement_mask = np.zeros((420, 710), dtype=np.uint8) # Adjusted to target size

        print(f"DEBUG: In detect_settlements, returning settlement_map_pil type: {type(settlement_map_pil)}, mask type: {type(settlement_mask)}")
        print(f"DEBUG: In detect_settlements, settlement_map_pil is None: {settlement_map_pil is None}, mask is None: {settlement_mask is None}")
        if settlement_map_pil is not None:
            print(f"DEBUG: settlement_map_pil mode: {settlement_map_pil.mode}, size: {settlement_map_pil.size}")
        if settlement_mask is not None:
            print(f"DEBUG: settlement_mask shape: {settlement_mask.shape}, dtype: {settlement_mask.dtype}")

        return settlement_map_pil, settlement_mask

def highlight_vegetation(image):
    img = np.array(image.convert('RGB'))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    veg_mask = cv2.inRange(hsv, lower_green, upper_green) > 0

    # Overlay bright green
    overlay = img.copy()
    overlay[veg_mask] = [0, 255, 0]  # Bright green

    # Blend overlay with original image
    alpha = 0.5
    result = img.copy()
    result[veg_mask] = (alpha * overlay[veg_mask] + (1 - alpha) * img[veg_mask]).astype(np.uint8)

    # Create mask image
    veg_mask_img = np.zeros_like(img)
    veg_mask_img[veg_mask] = [255, 255, 255]
    veg_mask_img = Image.fromarray(veg_mask_img)

    return Image.fromarray(result), veg_mask_img