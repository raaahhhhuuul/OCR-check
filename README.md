# Scan to Notes AI

Scan to Notes AI converts image-based scanned PDFs into clean, structured, editable notes and exports them as a proper text PDF.

## Features

- Drag-and-drop PDF upload + file picker
- 20MB upload limit
- Sequential multi-page processing with live progress status
- OCR with PaddleOCR (English model)
- OpenCV preprocessing for better OCR quality:
  - Grayscale conversion
  - Thresholding (binarization)
  - Noise reduction
  - Deskewing
- Text cleaning and note-style structuring
- Preview output text in browser
- Download generated clean PDF
- Graceful handling for invalid files and OCR failures

## Project Structure

project/
  static/
    styles.css
    script.js
  templates/
    index.html
  app.py

## Requirements

- Python 3.10+
- Poppler (required by pdf2image)
- (Optional) Tesseract OCR for fallback

## Setup

1) Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install Python packages:

```powershell
pip install -r requirements.txt
```

3) Install PaddleOCR and PaddlePaddle notes:

- The `paddleocr` package is already listed in `requirements.txt`.
- You also need a matching `paddlepaddle` wheel for your system.
- CPU example:

```powershell
pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

If that command changes over time, use the official Paddle installation selector and install the version matching your Python and OS.

4) Install Poppler (Windows):

- Download a Poppler Windows build.
- Add Poppler `bin` folder to your system `PATH`.
- Verify:

```powershell
where pdftoppm
```

5) Optional fallback: Install Tesseract OCR (Windows)

- Install Tesseract from UB Mannheim or another trusted installer.
- Add Tesseract install path to `PATH`.
- Verify:

```powershell
where tesseract
```

## Run Server

```powershell
python app.py
```

Then open:

http://127.0.0.1:5000

## API Summary

- `POST /upload`
  - Multipart form-data with `file` (PDF)
  - Returns: `job_id`
- `GET /status/<job_id>`
  - Returns processing state, progress, preview, and download URL when complete
- `GET /download/<filename>`
  - Downloads generated clean PDF
