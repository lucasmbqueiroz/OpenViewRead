from flask import Flask, render_template, request, send_from_directory, abort
import os
import re
import uuid
import unicodedata
import threading
from PIL import Image, ImageFilter, ImageOps
import pytesseract
import cv2
import numpy as np

app = Flask(__name__)

# Variável global para armazenar arquivo a deletar
files_to_delete = []

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

OCR_CONFIG = "--oem 3 -c preserve_interword_spaces=1 --dpi 300"
OCR_LANG = "por+equ"
TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE
ALLOWED_PSM = {"4", "6", "11"}
ALLOWED_PIPELINES = {"auto", "standard", "strong", "otsu"}

def otsu_threshold(gray: Image.Image) -> int:
    hist = gray.histogram()
    total = sum(hist)
    sum_total = sum(i * h for i, h in enumerate(hist))

    sum_b = 0
    weight_b = 0
    max_var = 0.0
    threshold = 127

    for i, h in enumerate(hist):
        weight_b += h
        if weight_b == 0:
            continue

        weight_f = total - weight_b
        if weight_f == 0:
            break

        sum_b += i * h
        mean_b = sum_b / weight_b
        mean_f = (sum_total - sum_b) / weight_f
        var_between = weight_b * weight_f * (mean_b - mean_f) ** 2

        if var_between > max_var:
            max_var = var_between
            threshold = i

    return threshold

def order_points(points: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = points.sum(axis=1)
    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]
    diff = np.diff(points, axis=1)
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]
    return rect

def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = int(max(width_a, width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = int(max(height_a, height_b))

    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))

def detect_page(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Filtrar contornos: apenas aqueles que são pelo menos 10% da imagem
    image_area = image.shape[0] * image.shape[1]
    min_area = image_area * 0.1
    
    for contour in contours[:10]:  # Verificar top 10
        contour_area = cv2.contourArea(contour)
        
        # Pular contornos muito pequenos
        if contour_area < min_area:
            continue
        
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        
        if len(approx) == 4:
            return four_point_transform(image, approx.reshape(4, 2).astype("float32"))

    # Se não encontrou quadrilátero bom, retornar imagem original
    return image

def deskew_image(image: np.ndarray) -> np.ndarray:
    """Detecta e corrige inclinação da imagem (skew correction)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
    if lines is None or len(lines) == 0:
        return image
    
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.arctan2(y2 - y1, x2 - x1)
        angles.append(np.degrees(angle))
    
    median_angle = np.median(angles)
    if abs(median_angle) > 45:
        median_angle = 90 - abs(median_angle) if median_angle > 0 else -90 + abs(median_angle)
    
    if abs(median_angle) < 1:
        return image
    
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    return rotated

def remove_shadows(gray: np.ndarray) -> np.ndarray:
    """Remove sombras e melhora uniformidade de iluminação."""
    # Usar imagem em grayscale já convertida
    # Criar uma máscara de sombra usando dilatação
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(gray, kernel, iterations=3)
    
    # Normalizar para remover sombras
    normalized = cv2.divide(gray, dilated, scale=255)
    
    return normalized

def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Melhora contraste para texto de livro."""
    # CLAHE agressivo para livros
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Histogram stretching
    p2, p98 = np.percentile(enhanced, (2, 98))
    enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
    
    return enhanced

def denoise_image(gray: np.ndarray) -> np.ndarray:
    """Denoising multilevel para remover ruído e artefatos."""
    # Bilateral filter para preservar bordas
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Morphological opening para remover ruído pequeno
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Median blur para alisar
    denoised = cv2.medianBlur(denoised, 5)
    
    return denoised

def despeckle_image(bw: np.ndarray) -> np.ndarray:
    """Remove pequenos pontos (speckles) que confundem OCR."""
    # Remove componentes pequenas (ruído)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    
    # Erosão dupla para remover pontos isolados
    despecked = cv2.erode(bw, kernel, iterations=1)
    despecked = cv2.erode(despecked, kernel, iterations=1)
    
    # Dilatação dupla para recuperar tamanho
    despecked = cv2.dilate(despecked, kernel, iterations=2)
    
    return despecked

def strengthen_text(bw: np.ndarray) -> np.ndarray:
    """Fortalece caracteres através de operações morfológicas."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    
    # Dilate para preencher pequenos furos em caracteres
    strengthened = cv2.dilate(bw, kernel, iterations=1)
    
    # Erode para recuperar a forma original
    strengthened = cv2.erode(strengthened, kernel, iterations=1)
    
    return strengthened

def preprocess_image(image: Image.Image, pipeline: str) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")

    cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Upscaling inteligente: 3x para imagens pequenas
    if max(cv_image.shape[:2]) < 1200:
        scale = 3
        cv_image = cv2.resize(cv_image, (cv_image.shape[1] * scale, cv_image.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
    elif max(cv_image.shape[:2]) < 1600:
        scale = 2
        cv_image = cv2.resize(cv_image, (cv_image.shape[1] * scale, cv_image.shape[0] * scale), interpolation=cv2.INTER_CUBIC)

    # Detecção e perspectiva
    cv_image = detect_page(cv_image)
    
    # Correção de inclinação (skew correction)
    cv_image = deskew_image(cv_image)

    # Conversão para escala de cinza
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    
    # Remoção de sombras (leve)
    gray = remove_shadows(gray)
    
    if pipeline == "strong":
        # Pipeline STRONG: pré-processamento completo
        # Melhora de contraste
        gray = enhance_contrast(gray)
        
        # Denoising multilevel
        gray = denoise_image(gray)
        
        # Threshold adaptativo (mais fino)
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12)
        
        # Fortalecimento de caracteres
        bw = strengthen_text(bw)
    else:
        # Pipeline STANDARD/LIGHT: conservador, pré-processamento mínimo
        # Apenas threshold adaptativo simples
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 10)
    
    return Image.fromarray(bw)

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    
    # Limpeza de espaços
    text = re.sub(r"[ \t]+", " ", text)
    
    # Remove números de página isolados
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    
    # Remove hífen de quebra de linha
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    
    # Reduz múltiplas quebras de linha
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Remove caracteres especiais comuns de OCR deficiente e símbolos raros
    # Mantém apenas: pontuação normal, acentos, hífen, parênteses, aspas comuns
    text = re.sub(r"[|*~•¹²³º»«%—…†‡‰ﬀﬁﬂ]+", " ", text)
    
    # Corrige erros comuns de OCR em português
    # Mas cuidado: não cometer erros (ex: "1o" pode ser ordinal)
    text = re.sub(r"\bl\b", "I", text)  # "l" isolado -> "I"
    text = re.sub(r"\b0\b", "O", text)  # "0" isolado -> "O" (cuidado com nomes)
    
    # Remove palavras muito curtas (< 2 chars) exceto artigos válidos
    # Artigos válidos em português: a, o, e, de, em, à, etc
    valid_short_words = {"a", "o", "e", "de", "em", "à", "é", "já", "lá", "há", "se", "me", "te", "se", "ou", "ai", "in", "2º", "3º"}
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        words = line.split()
        cleaned_words = []
        for word in words:
            # Manter se for válido ou tiver >= 2 caracteres (letras + acentos)
            alpha_count = sum(1 for c in word if c.isalpha())
            if alpha_count >= 2 or word.lower() in valid_short_words:
                cleaned_words.append(word)
        cleaned_lines.append(" ".join(cleaned_words))
    text = "\n".join(cleaned_lines)
    
    # Espaçamento correto com pontuação
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?=\w)", r"\1 ", text)
    
    # Remove espaços múltiplos novamente
    text = re.sub(r" +", " ", text)
    
    # Limpeza de linhas vazias e espaços extras
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)

def score_text(text: str) -> float:
    if not text:
        return 0.0

    total = len(text)
    letters = sum(ch.isalpha() for ch in text)
    bad = sum(ch in "|~*�" for ch in text)
    words = re.findall(r"[A-Za-zÀ-ÿ]{3,}", text)
    lines = [line for line in text.split("\n") if line.strip()]
    
    # Métrica original
    letter_ratio = letters / max(total, 1)
    word_score = len(words) / max(len(lines), 1)
    noise_ratio = bad / max(total, 1)
    
    # Novas métricas
    # Palavras muito curtas (< 3 chars) indicam OCR ruim
    short_words = len(re.findall(r"\b[A-Za-zÀ-ÿ]{1,2}\b", text))
    short_word_penalty = short_words / max(len(words), 1) if words else 0
    
    # Linhas muito curtas (< 10 chars) indicam problemas
    short_lines = sum(1 for line in lines if len(line) < 10)
    short_line_ratio = short_lines / max(len(lines), 1)
    
    # Acrônimos e CAPS (esperado em livros) = bom
    caps_words = len(re.findall(r"\b[A-Z]{2,}\b", text))
    caps_score = caps_words / max(len(words), 1) if words else 0
    
    # Score final (ponderado)
    score = (letter_ratio * 2.0) + (word_score * 0.5) + (caps_score * 0.3) - (noise_ratio * 3.0) - (short_word_penalty * 1.0) - (short_line_ratio * 0.5)
    
    return score

@app.get("/")
def index():
    return render_template("upload.html")

@app.post("/upload")
def upload():
    if "image" not in request.files:
        return render_template("result.html", text="No file provided.", text_file=None, pipeline_used=None), 400

    image_files = request.files.getlist("image")
    image_files = [f for f in image_files if f and f.filename]
    if not image_files:
        return render_template("result.html", text="No file selected.", text_file=None, pipeline_used=None), 400

    psm = request.form.get("psm", "4")
    if psm not in ALLOWED_PSM:
        psm = "4"

    pipeline = request.form.get("pipeline", "standard")
    if pipeline not in ALLOWED_PIPELINES:
        pipeline = "standard"

    ocr_config = f"{OCR_CONFIG} --psm {psm}"
    texts = []
    pipeline_used = pipeline

    for image_file in image_files:
        ext = os.path.splitext(image_file.filename)[1].lower() or ".png"
        filename = f"{uuid.uuid4().hex}{ext}"
        file_path = os.path.join(UPLOAD_DIR, filename)
        image_file.save(file_path)

        try:
            image = Image.open(file_path)
            if pipeline == "auto":
                best_text = ""
                best_score = float("-inf")
                best_pipeline = "standard"
                # Testar apenas standard e strong (otsu descartado)
                for option in ("standard", "strong"):
                    processed = preprocess_image(image, option)
                    candidate = pytesseract.image_to_string(processed, lang=OCR_LANG, config=ocr_config)
                    candidate = clean_text(candidate)
                    score = score_text(candidate)
                    if score > best_score:
                        best_score = score
                        best_text = candidate
                        best_pipeline = option
                text = best_text
                pipeline_used = best_pipeline
            else:
                processed = preprocess_image(image, pipeline)
                text = pytesseract.image_to_string(processed, lang=OCR_LANG, config=ocr_config)
                text = clean_text(text)

            if text:
                texts.append(text)
        except Exception as exc:
            return render_template("result.html", text=f"OCR error: {exc}", text_file=None, pipeline_used=None), 500
        finally:
            try:
                os.remove(file_path)
            except OSError:
                pass

    full_text = "\n\n".join(texts)

    return render_template("result.html", text=full_text, text_file=None, pipeline_used=pipeline_used)

@app.post("/generate-txt")
def generate_txt():
    """Gera arquivo .txt sob demanda para download"""
    data = request.get_json()
    text = data.get("text", "")
    
    if not text:
        return {"error": "No text provided"}, 400
    
    text_filename = f"{uuid.uuid4().hex}.txt"
    text_path = os.path.join(UPLOAD_DIR, text_filename)
    
    try:
        with open(text_path, "w", encoding="utf-8") as text_file:
            text_file.write(text)
        return {"filename": text_filename}
    except Exception as e:
        return {"error": str(e)}, 500

@app.get("/download/<path:filename>")
def download(filename: str):
    if not filename.lower().endswith(".txt"):
        abort(404)
    
    file_path = os.path.join(UPLOAD_DIR, filename)
    
    # Registrar arquivo para ser deletado após resposta
    def delete_after_send():
        import time
        time.sleep(0.5)  # Pequeno delay para garantir envio completo
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"✓ Arquivo deletado: {filename}")
        except Exception as e:
            print(f"✗ Erro ao deletar {filename}: {e}")
    
    # Iniciar delete em thread separada
    thread = threading.Thread(target=delete_after_send, daemon=True)
    thread.start()
    
    return send_from_directory(UPLOAD_DIR, filename, as_attachment=True)

def delete_file_on_close(file_path):
    """Deleta arquivo após resposta ser enviada"""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        print(f"Erro ao deletar arquivo {file_path}: {e}")

if __name__ == "__main__":
    app.run(debug=True)
