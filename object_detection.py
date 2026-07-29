"""
Project 4 - Path 2: Object Detection with MobileNet-SSD
DecodeLabs - Image or Text Recognition (Basic)

Pipeline:
  1. Load pre-trained MobileNet-SSD model (Caffe: .prototxt + .caffemodel)
  2. Build a 4D "blob" from the input image (cv2.dnn.blobFromImage)
  3. Forward pass through the network -> raw predictions
  4. Decode (X, Y, W, H) bounding boxes + Softmax confidence per detection
  5. Apply the 80% confidence gate (drop anything below threshold)
  6. Draw boxes + labels on the image and save/display the result

Requirements:
    pip install -r requirements.txt

Model files (not included - download once, ~23MB total):
    prototxt:   https://github.com/chuanqi305/MobileNet-SSD/blob/master/deploy.prototxt
    caffemodel: https://github.com/chuanqi305/MobileNet-SSD/blob/master/mobilenet_iter_73000.caffemodel
    Place both files inside the models/ folder.
"""

import cv2
import numpy as np
import argparse
import os

# COCO/VOC-style class labels used by this specific MobileNet-SSD model
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor"
]

CONFIDENCE_THRESHOLD = 0.80  # The "80% Gate" from the mission parameters


def load_model(prototxt_path: str, model_path: str):
    if not os.path.exists(prototxt_path) or not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model files missing. Download deploy.prototxt and "
            "mobilenet_iter_73000.caffemodel into the models/ folder (see README)."
        )
    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
    return net


def detect_objects(net, image, confidence_threshold: float = CONFIDENCE_THRESHOLD):
    (h, w) = image.shape[:2]

    # Step 2: Blob construction - mean subtraction + scale to 300x300
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        scalefactor=0.007843,
        size=(300, 300),
        mean=127.5
    )

    # Step 3: Forward pass
    net.setInput(blob)
    detections = net.forward()

    results = []
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])

        # Step 5: The 80% confidence gate
        if confidence >= confidence_threshold:
            idx = int(detections[0, 0, i, 1])
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            label = CLASSES[idx] if idx < len(CLASSES) else f"class_{idx}"
            results.append((label, confidence, (startX, startY, endX, endY)))

    return results


def draw_detections(image, results):
    for label, confidence, (startX, startY, endX, endY) in results:
        text = f"{label}: {confidence * 100:.1f}%"
        cv2.rectangle(image, (startX, startY), (endX, endY), (0, 140, 255), 2)
        y = startY - 10 if startY - 10 > 10 else startY + 20
        cv2.putText(
            image, text, (startX, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2
        )
    return image


def main():
    parser = argparse.ArgumentParser(description="Project 4 - Object Detection")
    parser.add_argument(
        "--image", type=str, default="../sample_images/sample.jpg",
        help="Path to the input image"
    )
    parser.add_argument(
        "--prototxt", type=str, default="../models/deploy.prototxt"
    )
    parser.add_argument(
        "--model", type=str, default="../models/mobilenet_iter_73000.caffemodel"
    )
    parser.add_argument(
        "--confidence", type=float, default=CONFIDENCE_THRESHOLD,
        help="Minimum confidence to keep a detection (default 0.80)"
    )
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"[ERROR] Image not found: {args.image}")
        print("Place a sample image in the sample_images/ folder or pass --image <path>")
        return

    print("[INFO] Loading MobileNet-SSD model...")
    net = load_model(args.prototxt, args.model)

    print(f"[INFO] Loading image: {args.image}")
    image = cv2.imread(args.image)

    print(f"[INFO] Running detection (confidence gate: {args.confidence * 100:.0f}%)...")
    results = detect_objects(net, image, args.confidence)

    print("\n" + "=" * 50)
    print("DETECTIONS (validated, >= threshold)")
    print("=" * 50)
    if results:
        for label, confidence, box in results:
            print(f"- {label}: {confidence * 100:.2f}%  bbox={box}")
    else:
        print("(no objects passed the confidence gate)")
    print("=" * 50)

    output_image = draw_detections(image.copy(), results)
    out_path = "detected_output.png"
    cv2.imwrite(out_path, output_image)
    print(f"[INFO] Output image with bounding boxes saved to: {out_path}")


if __name__ == "__main__":
    main()
