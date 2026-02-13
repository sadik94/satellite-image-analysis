# Satellite Image Analysis System

A comprehensive satellite image analysis system built with Streamlit, leveraging Computer Vision and AI to extract insights from remote sensing data.

## Features

- **Spatial Analysis**
  - Water body detection
  - Vegetation analysis
  - Urban area detection
  - Bare soil identification
  - Transportation network detection

- **Temporal Analysis**
  - Change detection
  - Agricultural cycle analysis
  - Urban growth tracking
  - Forest coverage change monitoring

- **Feature Detection**
  - Land use classification
  - Object detection
  - Image segmentation

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd satellite-image-analysis
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Streamlit application:
```bash
streamlit run app.py
```

2. Open your web browser and navigate to the URL shown in the terminal (typically http://localhost:8501)

3. Upload a satellite image and select the desired analysis options from the sidebar

## Supported Image Formats

- GeoTIFF (.tif, .tiff)
- JPEG (.jpg, .jpeg)
- PNG (.png)

## Requirements

- Python 3.8+
- See requirements.txt for full list of dependencies

## Project Structure

```
satellite-image-analysis/
├── app.py              # Main Streamlit application
├── image_analysis.py   # Image analysis module
├── requirements.txt    # Project dependencies
└── README.md          # Project documentation
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details. 