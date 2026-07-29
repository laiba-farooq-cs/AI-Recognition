# Project 4 — Image or Text Recognition (Basic)

DecodeLabs AI Engineering Track — Optional Mastery Phase.
Implements **two paths** using pre-trained libraries (no training from scratch):

- **Path 1 — OCR** (`ocr/ocr_recognition.py`): extracts text from an image using `pytesseract`.
- **Path 2 — Object Detection** (`object_detection/object_detection.py`): detects objects using `MobileNet-SSD` via `cv2.dnn`.

Both paths follow the required pipeline: pre-processing → model inference → 80% confidence gate → visual output.

## Project Structure

```
project4-ai-recognition/
├── ocr/
│   └── ocr_recognition.py
├── object_detection/
│   └── object_detection.py
├── models/                # MobileNet-SSD files go here (see below)
├── sample_images/         # put your test images here
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup (Local / VS Code)

1. **Open the folder in VS Code:**
   `File > Open Folder... > project4-ai-recognition`

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tesseract OCR engine** (required for Path 1 — `pytesseract` is only a wrapper):
   - Windows: https://github.com/UB-Mannheim/tesseract/wiki
   - Mac: `brew install tesseract`
   - Linux: `sudo apt install tesseract-ocr`

   If Tesseract isn't on your PATH, uncomment this line in `ocr_recognition.py` and set the real path:
   ```python
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

5. **Download MobileNet-SSD model files** (required for Path 2 only, ~23MB):
   - `deploy.prototxt`: https://github.com/chuanqi305/MobileNet-SSD/blob/master/deploy.prototxt
   - `mobilenet_iter_73000.caffemodel`: https://github.com/chuanqi305/MobileNet-SSD/blob/master/mobilenet_iter_73000.caffemodel

   Place both inside the `models/` folder.

6. **Add a test image** to `sample_images/` (e.g. `sample.jpg`).

## Running

**OCR:**
```bash
cd ocr
python ocr_recognition.py --image ../sample_images/sample.jpg --psm 6
```

**Object Detection:**
```bash
cd object_detection
python object_detection.py --image ../sample_images/sample.jpg
```

Both scripts print results to the terminal and save an output image
(`processed_output.png` / `detected_output.png`) so you can visually confirm the result.

## Pushing to GitHub

From inside the `project4-ai-recognition` folder:

```bash
git init
git add .
git commit -m "Project 4: OCR and Object Detection pipeline"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

> Tip: create the empty repo on github.com first (no README/license), then copy its URL for the `git remote add` command above.

## Notes

- The `.gitignore` already excludes the `venv/` folder, model binaries, and generated output images so your repo stays lightweight.
- The 80% confidence threshold is enforced in both scripts, matching the project's minimum accuracy requirement.
