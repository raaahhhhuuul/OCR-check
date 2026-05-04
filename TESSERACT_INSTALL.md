# Fix: Install Tesseract OCR (Recommended Solution)

## Problem
PaddleOCR v3 has a known Windows CPU backend incompatibility that prevents text extraction. The app needs an alternative OCR engine to work.

## Solution: Install Tesseract OCR

**Option 1: Tesseract Windows Installer (EASIEST)**

1. Download the latest Tesseract installer from:
   ```
   https://github.com/UB-Mannheim/tesseract/wiki
   ```
   Look for the latest `.exe` file (e.g., `tesseract-ocr-w64-setup-v5.3.3.exe`)

2. Run the installer:
   - Choose default installation location (`C:\Program Files\Tesseract-OCR`)
   - During install, select **English language support** when prompted
   - Complete the installation

3. Verify installation in PowerShell:
   ```powershell
   tesseract --version
   ```
   Should print: `tesseract 5.x.x` with language list

4. **The installer automatically adds Tesseract to Windows PATH** ✓

---

## Using the Fixed App

After installing Tesseract:

1. **Backup your original app.py:**
   ```powershell
   copy app.py app_backup.py
   copy app_fixed.py app.py
   ```

2. **Run the fixed app:**
   ```powershell
   cd c:\Users\Rahul\Desktop\ocr
   .\.venv\Scripts\python.exe app.py
   ```

3. **Expected behavior:**
   - Server starts with Tesseract available
   - Upload PDF → Tesseract extracts text → Clean PDF generated
   - If both Tesseract AND PaddleOCR work, Tesseract is used (more stable)

---

## How the Fixed App Works

```python
# Priority order:
1. Try Tesseract (stable, reliable)
2. If Tesseract returns nothing, try PaddleOCR
3. If both fail, return empty text with helpful error message
```

**Key improvements:**
- ✅ Gracefully handles PaddleOCR initialization failures
- ✅ Doesn't crash if PaddleOCR is unavailable
- ✅ Better error messages for users
- ✅ More detailed logging (what's working, what's failing)

---

## Alternative: If You Can't Install Tesseract

If you don't want to install Tesseract, **downgrade PaddleOCR to v2** (works on Windows):

```powershell
.\.venv\Scripts\python.exe -m pip uninstall paddleocr -y
.\.venv\Scripts\python.exe -m pip install "paddleocr==2.8.1"
```

Then use the original `app.py` (or the fixed one without Tesseract).

---

## Troubleshooting

**Q: tesseract --version still says "not found" after install**
- A: Close PowerShell and reopen it (PATH environment variables refresh on shell restart)

**Q: Still getting "No text extracted" errors**
- A: The PDF might be scanned at low quality. Try:
  - Sharpening the source scan
  - Ensuring image DPI is 300+ (current preprocessing targets this)
  - Checking that PDF doesn't have security restrictions

**Q: Tesseract installed but pytesseract still can't find it**
- A: Manually set path in app.py:
  ```python
  pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
  ```
  Add this near line 20 in app.py before using pytesseract.

---

## Next Steps

1. Install Tesseract
2. Replace `app.py` with `app_fixed.py`
3. Test with a scanned PDF
4. Upload via the web UI and verify text extraction

Done! The app should now work end-to-end.
