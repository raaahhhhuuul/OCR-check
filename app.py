import os
import re
import uuid
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from paddleocr import PaddleOCR  # type: ignore[reportMissingImports]
from pdf2image import convert_from_path
from fpdf import FPDF

try:
    import pytesseract
except Exception:
    pytesseract = None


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

OCR_ENGINE = None
OCR_INIT_ERROR = ""
ocr_lock = threading.Lock()

jobs = {}
jobs_lock = threading.Lock()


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


def get_ocr_engine():
    global OCR_ENGINE
    global OCR_INIT_ERROR

    if OCR_ENGINE is not None:
        return OCR_ENGINE

    with ocr_lock:
        if OCR_ENGINE is not None:
            return OCR_ENGINE

        try:
            # PaddleOCR v3 uses `use_textline_orientation` instead of deprecated `use_angle_cls`.
            OCR_ENGINE = PaddleOCR(use_textline_orientation=True, lang="en")
            OCR_INIT_ERROR = ""
        except Exception as ex:
            OCR_ENGINE = None
            OCR_INIT_ERROR = str(ex)

    return OCR_ENGINE


def preprocess_image_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
    """
    PaddleOCR v3 requires 3-channel color images, NOT grayscale.
    Apply only minimal preprocessing to preserve text while keeping color channels.
    """
    # Ensure image is 3-channel BGR (not grayscale)
    if len(image_bgr.shape) == 2:
        # Convert grayscale to BGR if input was somehow grayscale
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    
    # Apply light denoising to reduce artifacts
    denoised = cv2.medianBlur(image_bgr, 3)
    
    # Light contrast adjustment
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Enhance L channel (lightness) with CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    enhanced = cv2.merge([l, a, b])
    result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    return result


def extract_text_paddle(processed_image: np.ndarray) -> str:
    engine = get_ocr_engine()
    if engine is None:
        print("[ERROR] OCR engine not initialized")
        return ""

    # PaddleOCR v3 REQUIRES 3-channel (BGR/RGB) images, NOT grayscale!
    if len(processed_image.shape) == 2:
        # Convert grayscale to BGR
        print("Converting grayscale to BGR (PaddleOCR v3 requires colors)")
        ocr_input = cv2.cvtColor(processed_image, cv2.COLOR_GRAY2BGR)
    else:
        ocr_input = processed_image

    print(f"OCR input: shape={ocr_input.shape}, dtype={ocr_input.dtype}, "
          f"min={ocr_input.min()}, max={ocr_input.max()}, channels={ocr_input.shape[2] if len(ocr_input.shape) == 3 else 'N/A'}")

    # Run OCR
    try:
        result = engine.ocr(ocr_input)
        print(f"OCR returned: type={type(result)}, length={len(result) if result else 0}")
    except Exception as ex:
        print(f"[ERROR] OCR failed: {ex}")
        traceback.print_exc()
        return ""

    # Extract text from result
    text = _extract_text_from_result(result)
    return text


def _extract_text_from_result(result) -> str:
    """Extract text from PaddleOCR result structure with detailed debug output."""
    lines = []

    if result is None:
        print("Result is None")
        return ""

    if isinstance(result, (list, tuple)) and len(result) == 0:
        print(f"Result is empty (type={type(result)}, len=0)")
        return ""

    print(f"Extracting from result: type={type(result)}, len={len(result) if hasattr(result, '__len__') else 'N/A'}")
    
    if isinstance(result, list) and result:
        # Log structure of first few items
        for i, item in enumerate(result[:3]):
            print(f"  result[{i}]: type={type(item)}, len={len(item) if hasattr(item, '__len__') else 'N/A'}")
            if isinstance(item, list) and len(item) > 0:
                print(f"    [{0}]: type={type(item[0])}, value={str(item[0])[:100]}")
                if len(item) > 1:
                    print(f"    [{1}]: type={type(item[1])}, value={str(item[1])[:100]}")

    # PaddleOCR v3 output is a list where each item is a text detection [[bbox], [text, conf]]
    def collect_text(node, depth=0):
        if node is None:
            return
        
        try:
            if isinstance(node, str):
                if node.strip():
                    lines.append(node.strip())
                return
            
            if isinstance(node, dict):
                for key in ("text", "rec_text", "content"):
                    value = node.get(key)
                    if isinstance(value, str) and value.strip():
                        lines.append(value.strip())
                for value in node.values():
                    collect_text(value, depth + 1)
                return
            
            if isinstance(node, (list, tuple)):
                # Try to extract text from [1] first (PaddleOCR format: [[bbox], [text, conf]])
                if len(node) >= 2:
                    text_info = node[1]
                    if isinstance(text_info, str):
                        if text_info.strip():
                            lines.append(text_info.strip())
                    elif isinstance(text_info, (list, tuple)) and len(text_info) > 0:
                        if isinstance(text_info[0], str) and text_info[0].strip():
                            lines.append(text_info[0].strip())
                
                # Also recursively check all items
                for i, item in enumerate(node):
                    if i != 1:  # Skip [1] since we already processed it
                        collect_text(item, depth + 1)
                return
        
        except Exception as ex:
            pass  # Skip malformed nodes silently

    collect_text(result)

    # Deduplicate while preserving order
    seen = set()
    ordered_lines = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            ordered_lines.append(line)

    print(f"_extract_text_from_result: extracted {len(ordered_lines)} lines, {sum(len(l.split()) for l in ordered_lines)} words total")
    return "\n".join(ordered_lines)


def extract_text_tesseract_fallback(processed_image: np.ndarray) -> str:
    if pytesseract is None:
        return ""

    try:
        return pytesseract.image_to_string(processed_image, lang="eng")
    except Exception:
        return ""


def clean_and_structure_text(raw_text: str) -> str:
    text = raw_text.replace("\r", "\n")

    # Merge hyphenated line wraps: "exam-\nple" -> "example"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Normalize internal spacing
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
            # Keep sentence flow by joining broken OCR lines.
            if buffer and re.match(r"^[a-z,.;:)]", line):
                buffer[-1] = f"{buffer[-1]} {line}"
            else:
                buffer.append(line)

    flush_buffer()

    # Build readable notes with spacing between sections.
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
                print(f"\nPage {idx}: Image shape={bgr.shape}, dtype={bgr.dtype}")
                
                processed = preprocess_image_for_ocr(bgr)
                print(f"Page {idx}: Preprocessed shape={processed.shape}, dtype={processed.dtype}")

                page_text = extract_text_paddle(processed)
                if not page_text.strip():
                    print(f"Page {idx}: PaddleOCR returned nothing, trying Tesseract fallback...")
                    fallback = extract_text_tesseract_fallback(processed)
                    page_text = fallback if fallback.strip() else ""
                    if page_text.strip():
                        print(f"Page {idx}: Tesseract succeeded with {len(page_text.split())} words")

                if page_text.strip():
                    all_page_texts.append(page_text.strip())
                    print(f"Page {idx}: ✓ Extracted {len(page_text.split())} words")
                else:
                    print(f"Page {idx}: ✗ No text extracted from page")
            except Exception as page_ex:
                print(f"Error processing page {idx}: {page_ex}")
                traceback.print_exc()
                # Continue with next page instead of failing entire job
                continue

        if not all_page_texts:
            print(f"\n✗ FAILED: No text extracted from any of {total_pages} pages")
            _set_job_error(
                job_id,
                f"OCR could not detect readable text in any of {total_pages} pages. "
                "Ensure your PDF contains clear, printed text (not handwriting or very faint text). "
                "Try: 1) Increasing PDF quality, 2) Scanning at higher DPI, 3) Using a clearer source image.",
            )
            return

        print(f"\n✓ Successfully extracted text from {len(all_page_texts)} of {total_pages} pages")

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
    app.run(debug=True)
