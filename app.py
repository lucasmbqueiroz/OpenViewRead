from flask import Flask, render_template, request
import os
import uuid
from PIL import Image
import pytesseract

app = Flask(__name__)

# Set the Tesseract path for Windows installs.
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
def index():
    return render_template("upload.html")

@app.post("/upload")
def upload():
    if "image" not in request.files:
        return render_template("result.html", text="No file provided."), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return render_template("result.html", text="No file selected."), 400

    ext = os.path.splitext(image_file.filename)[1].lower() or ".png"
    filename = f"{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(UPLOAD_DIR, filename)
    image_file.save(file_path)

    try:
        image = Image.open(file_path)
        text = pytesseract.image_to_string(image, lang="por")
    except Exception as exc:
        return render_template("result.html", text=f"OCR error: {exc}"), 500
    finally:
        try:
            os.remove(file_path)
        except OSError:
            pass

    return render_template("result.html", text=text)

if __name__ == "__main__":
    app.run(debug=True)
