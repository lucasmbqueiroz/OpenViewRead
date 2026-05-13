# OpenViewRead 📖

Advanced offline OCR application for extracting text from book photos. Built with Flask, Tesseract, and OpenCV with a modern, responsive web interface.

**Features:**
- 🎨 **Modern UI** with light/dark theme toggle
- 📸 **Smart Image Processing** with intelligent page detection and skew correction
- 🔄 **Multiple OCR Pipelines** (Auto, Standard, Strong) for optimal text extraction
- ⚙️ **Configurable PSM** for different text layouts
- 📊 **Real-time Statistics** showing character count, word count, and line count
- 📋 **Copy-to-Clipboard** with visual feedback
- ⬇️ **On-Demand Download** with auto-delete after retrieval
- 🎯 **Portuguese Language Support** with smart text cleaning
- 📱 **Fully Responsive** design (mobile, tablet, desktop)

## Requirements
- Python 3.10+
- Tesseract OCR installed

## Install Tesseract (Windows)
1. Download the installer from the [official UB Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki)
2. Install and note the path (usually `C:\Program Files\Tesseract-OCR\tesseract.exe`)
3. The path is already configured in `app.py`

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## How to Use

### Upload Page
1. **Drag & drop** book photos or click to select files
2. Choose **OCR Pipeline**:
   - **Auto**: Automatically selects best result (Standard or Strong)
   - **Standard**: Conservative processing for legible text
   - **Strong**: Aggressive enhancements for challenging images
3. Select **PSM** (Page Segmentation Mode) - default 4 works for most cases
4. Click **Send for Transcription**

### Results Page
- View extracted text with real-time statistics
- **Copy Texto**: Copy all text to clipboard
- **Gerar e Baixar .txt**: Generate and download file (auto-deletes after download)
- **Nova Transcrição**: Return to upload page
- 🌙/☀️ Toggle between light and dark themes

## Technical Details

### Image Processing Pipeline
- **Page Detection**: Automatic document boundary detection with quadrilateral perspective correction
- **Skew Correction**: Hough transform-based angle detection and rotation
- **Shadow Removal**: Morphological operations to normalize uneven lighting
- **Contrast Enhancement**: CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **Denoising**: Bilateral filtering + morphological operations
- **Text Strengthening**: Character reinforcement through morphological operations

### OCR Configuration
- **Language**: Portuguese (`por`) + Equipment symbols (`equ`)
- **DPI**: 300 (high quality)
- **Engine**: Tesseract OEM 3
- **Preprocessing**: Adaptive thresholding with configurable parameters

### Text Cleaning
- Removes OCR artifacts and special characters
- Normalizes unicode and line breaks
- Filters invalid short words
- Corrects common OCR mistakes
- Proper spacing around punctuation

## File Structure
```
OpenViewRead/
├── app.py                 # Flask application with OCR logic
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── templates/
    ├── upload.html       # Upload and configuration page
    └── result.html       # Results display page
```

## Project Features

### Frontend (HTML/CSS/JS)
- **Modern Design**: Gradient accents, smooth transitions
- **Theme System**: CSS custom properties for light/dark modes with localStorage persistence
- **Responsive Grid**: Mobile-first design with breakpoints at 480px and 600px
- **Interactive Elements**: Drag-and-drop, tooltips, loading states, visual feedback

### Backend (Python/Flask)
- **Efficient OCR**: Optimized preprocessing with intelligent pipeline selection
- **Smart Scoring**: Quality metrics to differentiate OCR results
- **File Management**: On-demand generation with automatic cleanup
- **Error Handling**: Graceful error messages and validation

## Notes
- Generated `.txt` files are automatically deleted after download
- Uploaded images are temporary and deleted after OCR processing
- All processing happens locally - no internet required
- Supports multiple file uploads in a single request
- Theme preference is saved locally in browser localStorage
