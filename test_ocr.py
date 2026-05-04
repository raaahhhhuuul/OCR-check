#!/usr/bin/env python
"""Quick test to verify PaddleOCR works - using minimal config."""

import numpy as np
import cv2
from paddleocr import PaddleOCR
import os

# Disable doc preprocessing to avoid Paddle backend issues
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

print("Initializing PaddleOCR (minimal config)...")
try:
    # Try with minimal config - no doc preprocessing
    ocr = PaddleOCR(lang="en", use_angle_cls=False, use_textline_orientation=False)
    print("[OK] PaddleOCR initialized")
except Exception as e:
    print(f"[ERROR] Could not initializeOCR: {e}")
    print("\nTrying with basic config...")
    ocr = PaddleOCR(lang="en")
    print("[OK] PaddleOCR initialized with defaults")

# Create a simple test image with text - MUST BE COLOR (BGR)
print("\nCreating test: color (BGR) image with text...")
img = np.ones((200, 400, 3), dtype=np.uint8) * 255  # 3 channels, white background
cv2.putText(img, "Hello World", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)  # Black text
cv2.putText(img, "Test 123", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)

print("Image shape:", img.shape, "dtype:", img.dtype)

# Test OCR
print("\nRunning OCR...")
try:
    result = ocr.ocr(img)
    print(f"[OK] OCR completed")
    print(f"Result type: {type(result)}, length: {len(result) if result else 0}")
except Exception as e:
    print(f"[ERROR] OCR failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Extract text
text_lines = []
if result and result[0]:
    print(f"\n[OK] Found {len(result[0])} text detections")
    for item_idx, item in enumerate(result[0][:10]):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text_info = item[1]
            if isinstance(text_info, (list, tuple)) and len(text_info) > 0:
                if isinstance(text_info[0], str):
                    text_lines.append(text_info[0])
                    print(f"  {item_idx}: '{text_info[0]}' (confidence: {text_info[1] if len(text_info) > 1 else 'N/A'})")

print(f"\nExtracted {len(text_lines)} text lines: {text_lines}")
print("\n[OK] Test completed!" if text_lines else "\n[FAIL] No text extracted")
