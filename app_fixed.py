import os
import re
import uuid
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from pdf2image import convert_from_path
from fpdf import FPDF

try:
    import pytesseract
except ImportError:
    pytesseract = None

# Try to import PaddleOCR but don't fail if it doesn't work
try:
    from paddleocr import PaddleOCR  # type: ignore[reportMissingImports]
    PADDLE_OCR_AVAILABLE = True
except Exception as e:
    print(f"[WARNING] PaddleOCR not available: {e}")
    PADDLE_OCR_AVAILABLE = False


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Ensure Poppler is available for pdf2image
POPPLER_PATH = None
if not os.getenv("POPPLER_PATH"):
    possible_paths = [
        r"C:\poppler\poppler-25.12.0\Library\bin",
        r"C:\Program Files\poppler\Library\bin",
        r"C:\Program Files (x86)\poppler\Library\bin",
    ]
    for path in possible_paths:
        if Path(path).exists():
            POPPLER_PATH = path
            os.environ["POPPLER_PATH"] = path
            if path not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{path};{os.environ.get('PATH', '')}"
            break
else:
    POPPLER_PATH = os.getenv("POPPLER_PATH")

ALLOWED_EXTENSIONS = {"pdf"}
MAX_FILE_SIZE_MB = 20
PREVIEW_WORD_LIMIT = 800
MAX_JOBS_IN_MEMORY = 100

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_MB * 1024 * 1024

jobs = {}
jobs_lock = threading.Lock()

# OCR engines - Tesseract first (most stable), PaddleOCR as fallback
OCR_ENGINE_PADDLE = None
PADDLE_INIT_ATTEMPTED = False
paddle_lock = threading.Lock()


def _safe_filename(filename: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
    return clean or "uploaded.pdf"


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _update_job(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)


def _set_job_error(job_id: str, message: str):
    _update_job(
        job_id,
        status="failed",
        message=message,
        done=True,
    )


def _cleanup_old_jobs():
    with jobs_lock:
        if len(jobs) <= MAX_JOBS_IN_MEMORY:
            return
        items = sorted(jobs.items(), key=lambda x: x[1].get("created_order", 0))
        to_remove = len(jobs) - MAX_JOBS_IN_MEMORY
        for i in range(to_remove):
            jobs.pop(items[i][0], None)


def get_paddle_ocr_engine():
    """Try to initialize PaddleOCR, but don't fail if it doesn't work."""
    global OCR_ENGINE_PADDLE, PADDLE_INIT_ATTEMPTED
    
    if PADDLE_INIT_ATTEMPTED:
        return OCR_ENGINE_PADDLE
    
    with paddle_lock:
        if PADDLE_INIT_ATTEMPTED:
            return OCR_ENGINE_PADDLE
        
        PADDLE_INIT_ATTEMPTED = True
        
        if not PADDLE_OCR_AVAILABLE:
            print("[INFO] PaddleOCR module is not available")
            return None
        
        try:
            print("[INFO] Attempting to initialize PaddleOCR...")
            OCR_ENGINE_PADDLE = PaddleOCR(lang="en")
            print("[OK] PaddleOCR initialized successfully")
            return OCR_ENGINE_PADDLE
        except Exception as e:
            print(f"[WARNING] PaddleOCR initialization failed: {e}")
            print("[INFO] Will use Tesseract as primary OCR engine")
            return None


def preprocess_image_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
    """Light preprocessing to enhance OCR accuracy without destroying text."""
    # Ensure 3 channels for consistency
    if len(image_bgr.shape) == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    
    # Light denoising
    denoised = cv2.medianBlur(image_bgr, 3)
    
    # Mild contrast enhancement using CLAHE on lightness channel
    try:
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        return result
    except Exception:
        # If color enhancement fails, return denoised
        return denoised


def extract_text_paddle(processed_image: np.ndarray) -> str:
    """Extract text using PaddleOCR (returns empty string if unavailable)."""
    engine = get_paddle_ocr_engine()
    if engine is None:
        return ""
    
    # Ensure 3 channels (PaddleOCR requires color images)
    if len(processed_image.shape) == 2:
        ocr_input = cv2.cvtColor(processed_image, cv2.COLOR_GRAY2BGR)
    else:
        ocr_input = processed_image
    
    try:
        result = engine.ocr(ocr_input)
        return _extract_text_from_paddle_result(result)
    except Exception as e:
        print(f"[WARNING] PaddleOCR execution failed: {e}")
        return ""


def _extract_text_from_paddle_result(result) -> str:
    """Extract text from PaddleOCR output."""
    lines = []
    
    if not result:
        return ""
    
    def collect_text(node):
        try:
            if isinstance(node, str):
                if node.strip():
                    lines.append(node.strip())
            elif isinstance(node, dict):
                for key in ("text", "rec_text"):
                    value = node.get(key)
                    if isinstance(value, str) and value.strip():
                        lines.append(value.strip())
                for value in node.values():
                    collect_text(value)
            elif isinstance(node, (list, tuple)):
                if len(node) >= 2:
                    text_info = node[1]
                    if isinstance(text_info, str):
                        if text_info.strip():
                            lines.append(text_info.strip())
                    elif isinstance(text_info, (list, tuple)) and len(text_info) > 0:
                        if isinstance(text_info[0], str) and text_info[0].strip():
                            lines.append(text_info[0].strip())
                for i, item in enumerate(node):
                    if i != 1:
                        collect_text(item)
        except (IndexError, TypeError, AttributeError):
            pass
    
    collect_text(result)
    
    seen = set()
    ordered_lines = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            ordered_lines.append(line)
    
    return "\n".join(ordered_lines)


def extract_text_tesseract(processed_image: np.ndarray) -> str:
    """Extract text using Tesseract OCR."""
    if pytesseract is None:
        print("[WARNING] pytesseract is not installed")
        return ""
    
    # Convert to grayscale for Tesseract
    if len(processed_image.shape) == 3:
        gray = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = processed_image
    
    try:
        print("[INFO] Running Tesseract OCR...")
        text = pytesseract.image_to_string(gray, lang="eng")
        if text.strip():
            print(f"[OK] Tesseract extracted {len(text.split())} words")
        return text
    except Exception as e:
        print(f"[WARNING] Tesseract failed: {e}")
        return ""


def extract_text(processed_image: np.ndarray) -> str:
    """Try multiple OCR engines in order of preference."""
    # Try Tesseract first (most stable)
    text = extract_text_tesseract(processed_image)
    if text.strip():
        return text
    
    # Fallback to PaddleOCR if available
    print("[INFO] Tesseract returned nothing, trying PaddleOCR...")
    text = extract_text_paddle(processed_image)
    if text.strip():
        return text
    
    print("[WARNING] Both OCR engines failed to extract text")
    return ""


def clean_and_structure_text(raw_text: str) -> str:
    text = raw_text.replace("\r", "\n")

    # Merge hyphenated line wraps
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Normalize spacing
    text = re.sub(r"[ \t]+", " ", text)

    lines = [ln.strip() for ln in text.split("\n")]
    grouped = []
    buffer = []

    def flush_buffer():
        if buffer:
            paragraph = " ".join(buffer).strip()
            if paragraph:
                grouped.append(paragraph)
            buffer.clear()

    for line in lines:
        if not line:
            flush_buffer()
            continue

        looks_like_heading = (
            (line.isupper() and len(line.split()) <= 10 and len(line) < 80)
            or line.endswith(":")
            or (re.match(r"^[0-9]+[.)]\s+[A-Z].*", line) is not None)
        )

        if looks_like_heading:
            flush_buffer()
            heading = re.sub(r"\s+", " ", line).strip()
            grouped.append(f"\n{heading}\n")
        else:
            if buffer and re.match(r"^[a-z,.;:)]", line):
                buffer[-1] = f"{buffer[-1]} {line}"
            else:
                buffer.append(line)

    flush_buffer()

    cleaned_blocks = []
    for block in grouped:
        block = block.strip()
        if not block:
            continue
        if block.isupper() or block.endswith(":") or len(block.split()) <= 8:
            cleaned_blocks.append(block)
        else:
            block = re.sub(r"\s+", " ", block)
            cleaned_blocks.append(block)

    final_text = "\n\n".join(cleaned_blocks)
    final_text = re.sub(r"\n{3,}", "\n\n", final_text).strip()

    return final_text


def generate_clean_pdf(text: str, output_path: Path):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Generated Notes", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 11)

    for block in text.split("\n\n"):
        safe_block = block.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 7, safe_block)
        pdf.ln(1)

    pdf.output(str(output_path))


def process_pdf_job(job_id: str, input_pdf_path: Path, original_name: str):
    try:
        _update_job(job_id, status="processing", message="Preparing pages...")

        pages = convert_from_path(
            str(input_pdf_path),
            dpi=300,
            poppler_path=POPPLER_PATH,
        )
        if not pages:
            _set_job_error(job_id, "No pages found in the PDF.")
            return

        total_pages = len(pages)
        _update_job(job_id, total_pages=total_pages)

        all_page_texts = []

        for idx, pil_page in enumerate(pages, start=1):
            try:
                _update_job(
                    job_id,
                    current_page=idx,
                    message=f"Processing page {idx} of {total_pages}...",
                )

                rgb = np.array(pil_page)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                
                processed = preprocess_image_for_ocr(bgr)
                page_text = extract_text(processed)

                if page_text.strip():
                    all_page_texts.append(page_text.strip())
                    print(f"[OK] Page {idx}: Extracted {len(page_text.split())} words")
                else:
                    print(f"[WARNING] Page {idx}: No text detected")
            except Exception as page_ex:
                print(f"[ERROR] Page {idx} failed: {page_ex}")
                traceback.print_exc()
                continue

        if not all_page_texts:
            print(f"[ERROR] No text extracted from any of {total_pages} pages")
            _set_job_error(
                job_id,
                "No readable text found in PDF. Ensure the PDF contains clear, printed text. "
                "Tesseract OCR is available but may need installation for best results.",
            )
            return

        print(f"[OK] Extracted text from {len(all_page_texts)} pages")
        raw_text = "\n\n".join(all_page_texts)
        cleaned = clean_and_structure_text(raw_text)
        
        if not cleaned.strip():
            _set_job_error(job_id, "Text cleaning produced empty output.")
            return

        output_name = f"notes_{job_id}.pdf"
        output_path = OUTPUT_DIR / output_name
        generate_clean_pdf(cleaned, output_path)

        words = cleaned.split()
        preview = " ".join(words[:PREVIEW_WORD_LIMIT])

        _update_job(
            job_id,
            status="completed",
            done=True,
            message="Conversion complete.",
            preview=preview,
            download_url=f"/download/{output_name}",
            word_count=len(words),
        )

    except Exception as ex:
        traceback.print_exc()
        _set_job_error(job_id, f"Processing failed: {str(ex)}")
    finally:
        try:
            if input_pdf_path.exists():
                input_pdf_path.unlink()
        except Exception:
            pass


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file field found."}), 400

    file = request.files["file"]

    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not _allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Please upload a PDF."}), 400

    safe_name = _safe_filename(file.filename)
    job_id = uuid.uuid4().hex
    input_name = f"{job_id}_{safe_name}"
    input_path = UPLOAD_DIR / input_name

    file.save(str(input_path))

    with jobs_lock:
        jobs[job_id] = {
            "status": "queued",
            "done": False,
            "message": "Job queued.",
            "current_page": 0,
            "total_pages": 0,
            "preview": "",
            "download_url": "",
            "created_order": len(jobs) + 1,
        }

    _cleanup_old_jobs()

    worker = threading.Thread(
        target=process_pdf_job,
        args=(job_id, input_path, safe_name),
        daemon=True,
    )
    worker.start()

    return jsonify(
        {
            "job_id": job_id,
            "message": "Upload successful. Processing started.",
        }
    )


@app.route("/status/<job_id>", methods=["GET"])
def status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        return jsonify({"error": "Job not found."}), 404

    return jsonify(job)


@app.route("/download/<filename>", methods=["GET"])
def download(filename: str):
    safe_name = _safe_filename(filename)
    file_path = OUTPUT_DIR / safe_name

    if not file_path.exists():
        return jsonify({"error": "File not found."}), 404

    return send_file(str(file_path), as_attachment=True, download_name="Generated_Notes.pdf")


@app.errorhandler(413)
def request_entity_too_large(_):
    return jsonify({"error": f"File is too large. Max size is {MAX_FILE_SIZE_MB}MB."}), 413


if __name__ == "__main__":
    print("\n[INFO] Scan to Notes AI - Starting Server")
    print(f"[INFO] Poppler path: {POPPLER_PATH if POPPLER_PATH else 'auto-detect'}")
    print(f"[INFO] Tesseract available: {pytesseract is not None}")
    print(f"[INFO] PaddleOCR module available: {PADDLE_OCR_AVAILABLE}")
    print("[INFO] Server starting on http://localhost:5000\n")
    
    app.run(debug=True)
