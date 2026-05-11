# OpenViewRead

A project to read photos from books and extract text using offline OCR with Tesseract.

## Requirements
- Python 3.10+
- Tesseract OCR installed

## Install Tesseract (Windows)
1. Download the installer from the official UB Mannheim builds.
2. Install and note the path, usually:
   C:\Program Files\Tesseract-OCR\tesseract.exe

If `pytesseract` cannot find it, set the path:

```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

Or add it inside `app.py` before calling OCR:

```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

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

Open http://127.0.0.1:5000 in your browser.

## Notes
- OCR language is set to Portuguese (`por`). Install the language pack if needed.
- Uploaded files are deleted after OCR completes.
