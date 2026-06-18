# Computer Vision Fundamentals for Object Detection

## A Beginner's Guide to Understanding YOLO, IoU, Augmentation, and Inference

---

## Table of Contents

1. [Introduction: What is Object Detection?](#1-introduction-what-is-object-detection)
2. [Understanding Images as Data](#2-understanding-images-as-data)
3. [Bounding Boxes: Locating Objects](#3-bounding-boxes-locating-objects)
4. [The YOLO Annotation Format](#4-the-yolo-annotation-format)
5. [Intersection over Union (IoU)](#5-intersection-over-union-iou)
6. [Mean Average Precision (mAP)](#6-mean-average-precision-map)
7. [Data Augmentation](#7-data-augmentation)
8. [Model Inference](#8-model-inference)
9. [Putting It All Together](#9-putting-it-all-together)
10. [Hands-On Exercises](#10-hands-on-exercises)

---

## 1. Introduction: What is Object Detection?

### The Problem We're Solving

Imagine you're watching a golf game on TV. Your eyes can instantly spot the golf ball, track its movement, and distinguish it from everything else in the scene. This seems effortless to us, but teaching a computer to do this is surprisingly complex.

**Object detection** is the computer vision task of:
1. **Finding** where objects are in an image (localization)
2. **Identifying** what those objects are (classification)

In this project, we're detecting golf balls in images. The computer needs to:
- Look at an image of a golf course
- Find any golf balls present
- Draw a box around each ball
- Report how confident it is about each detection

### Why This Matters

Object detection powers many real-world applications:
- **Self-driving cars**: Detecting pedestrians, vehicles, traffic signs
- **Medical imaging**: Finding tumors in X-rays
- **Sports analytics**: Tracking balls and players
- **Security systems**: Detecting people or objects
- **Manufacturing**: Quality control and defect detection

### The Golf Ball Challenge

Golf balls present interesting challenges for computer vision:
- They're **small** relative to the image size
- They're **white**, which can blend with sky or sand
- They can be **partially hidden** in grass
- **Lighting conditions** vary (sunny, cloudy, shadows)
- **Motion blur** when the ball is moving

This makes golf ball detection an excellent learning project!

---

## 2. Understanding Images as Data

### Pixels: The Building Blocks

A digital image is a grid of tiny colored squares called **pixels**. Each pixel has a color value.

```
Image dimensions are expressed as: Width x Height

Example: A 320x320 image has:
- 320 pixels horizontally (width)
- 320 pixels vertically (height)
- 320 × 320 = 102,400 total pixels
```

### Color Channels

Color images have three **channels**:
- **Red (R)**: How much red light (0-255)
- **Green (G)**: How much green light (0-255)
- **Blue (B)**: How much blue light (0-255)

```
A single pixel might be: [255, 255, 255] = White
                         [0, 0, 0]       = Black
                         [255, 0, 0]     = Pure Red
                         [0, 255, 0]     = Pure Green
                         [0, 0, 255]     = Pure Blue
```

### Image Shape in Code

In Python with OpenCV/NumPy, an image is a 3D array:

```python
import cv2

image = cv2.imread("golf_ball.jpg")
print(image.shape)  # Output: (320, 320, 3)
                    #         (height, width, channels)
```

**Important**: OpenCV uses **BGR** order (Blue, Green, Red), not RGB!

### Coordinate System

Images use a coordinate system where:
- **(0, 0)** is the **top-left** corner
- **X increases** going **right**
- **Y increases** going **down**

```
(0,0) ────────────────────► X (width)
  │
  │      Image
  │
  │
  ▼
  Y (height)
```

This is different from math class where Y typically increases upward!

---

## 3. Bounding Boxes: Locating Objects

### What is a Bounding Box?

A **bounding box** (bbox) is a rectangle that tightly surrounds an object. It's the simplest way to describe where an object is located in an image.

```
┌─────────────────────────────────────┐
│                                     │
│        ┌───────────┐                │
│        │           │                │
│        │   ⚪      │ ← Bounding box │
│        │  (ball)   │   around the   │
│        │           │   golf ball    │
│        └───────────┘                │
│                                     │
└─────────────────────────────────────┘
```

### Two Ways to Define a Bounding Box

#### Method 1: Corner Coordinates (x1, y1, x2, y2)

Define the **top-left** and **bottom-right** corners:

```
(x1, y1) ─────────────┐
    │                 │
    │     Object      │
    │                 │
    └─────────────────(x2, y2)
```

- `x1, y1`: Top-left corner coordinates
- `x2, y2`: Bottom-right corner coordinates
- Width = x2 - x1
- Height = y2 - y1

**Example**: A box from (100, 50) to (200, 150)
- Top-left: (100, 50)
- Bottom-right: (200, 150)
- Width: 200 - 100 = 100 pixels
- Height: 150 - 50 = 100 pixels

#### Method 2: Center + Dimensions (x_center, y_center, width, height)

Define the **center point** and the **size**:

```
         width
    ←───────────→
    ┌───────────┐  ↑
    │           │  │
    │     ●     │  │ height
    │  (center) │  │
    └───────────┘  ↓
```

- `x_center, y_center`: Center point of the box
- `width`: Box width
- `height`: Box height

**Example**: Center at (150, 100), size 100x100
- Center: (150, 100)
- Width: 100 pixels
- Height: 100 pixels
- Top-left would be: (100, 50)
- Bottom-right would be: (200, 150)

### Converting Between Formats

```python
# From center format to corner format:
x1 = x_center - width / 2
y1 = y_center - height / 2
x2 = x_center + width / 2
y2 = y_center + height / 2

# From corner format to center format:
x_center = (x1 + x2) / 2
y_center = (y1 + y2) / 2
width = x2 - x1
height = y2 - y1
```

---

## 4. The YOLO Annotation Format

### What is YOLO?

**YOLO** stands for "**Y**ou **O**nly **L**ook **O**nce." It's a family of object detection models known for being fast and accurate. YOLO popularized a specific annotation format that's now widely used.

### The YOLO Format

YOLO annotations are stored in `.txt` files with the same name as the image:

```
images/
    photo001.jpg
    photo002.jpg
labels/
    photo001.txt    ← Annotations for photo001.jpg
    photo002.txt    ← Annotations for photo002.jpg
```

### Format Structure

Each line in a YOLO annotation file represents one object:

```
<class_id> <x_center> <y_center> <width> <height>
```

**Crucially, all coordinates are NORMALIZED** (values between 0 and 1):

```
x_center_normalized = x_center_pixels / image_width
y_center_normalized = y_center_pixels / image_height
width_normalized = box_width_pixels / image_width
height_normalized = box_height_pixels / image_height
```

### Why Normalize?

Normalization makes annotations **resolution-independent**:

```
Original image: 1920x1080
Resized image:   640x360

With normalized coordinates:
- The same annotation file works for both!
- A ball at (0.5, 0.5) is always in the center
- A box with width 0.1 is always 10% of image width
```

### Example Annotation

```
Image: 320x320 pixels
Golf ball at pixel position (160, 160), size 20x20 pixels

Normalized values:
- x_center = 160 / 320 = 0.5
- y_center = 160 / 320 = 0.5
- width    = 20 / 320  = 0.0625
- height   = 20 / 320  = 0.0625

YOLO annotation line:
0 0.5 0.5 0.0625 0.0625
│ │   │   │      │
│ │   │   │      └── height (normalized)
│ │   │   └── width (normalized)
│ │   └── y_center (normalized)
│ └── x_center (normalized)
└── class_id (0 = golf ball)
```

### Converting YOLO to Pixel Coordinates

To draw a bounding box, we need to convert back to pixels:

```python
def denormalize_bbox(yolo_box, img_width, img_height):
    """Convert YOLO normalized coords to pixel coordinates."""
    class_id, x_center, y_center, width, height = yolo_box

    # Convert to pixel values
    x_center_px = x_center * img_width
    y_center_px = y_center * img_height
    width_px = width * img_width
    height_px = height * img_height

    # Convert to corner format
    x1 = int(x_center_px - width_px / 2)
    y1 = int(y_center_px - height_px / 2)
    x2 = int(x_center_px + width_px / 2)
    y2 = int(y_center_px + height_px / 2)

    return x1, y1, x2, y2
```

### Class IDs

The first number in each line is the **class ID**, which identifies what type of object it is:

```
classes.txt (or data.yaml):
0: golf_ball
1: golf_club
2: golfer

Annotation "0 0.5 0.5 0.1 0.1" means:
- Class 0 (golf_ball)
- Centered at (0.5, 0.5)
- Size 0.1 x 0.1 (10% of image)
```

---

## 5. Intersection over Union (IoU)

### The Problem: How Good is a Detection?

When our model predicts a bounding box, how do we measure if it's correct?

```
Ground Truth (actual):     Prediction (model output):
┌──────────┐               ┌──────────┐
│          │               │          │
│   ⚪     │               │    ⚪    │
│          │               │          │
└──────────┘               └──────────┘

Are these "close enough" to be considered correct?
```

We need a metric that quantifies overlap!

### What is IoU?

**Intersection over Union (IoU)**, also called the **Jaccard Index**, measures how much two boxes overlap:

```
        Area of Intersection
IoU = ─────────────────────────
         Area of Union
```

### Visual Explanation

```
Box A (Ground Truth):          Box B (Prediction):
┌──────────────┐               ┌──────────────┐
│              │               │              │
│              │               │              │
│              │               │              │
└──────────────┘               └──────────────┘

When they overlap:
┌──────────────┐
│    ┌─────────┼──────┐
│    │░░░░░░░░░│      │
│    │░░░░░░░░░│      │    ░░░ = Intersection
│    │░░░░░░░░░│      │
└────┼─────────┘      │
     │                │
     └────────────────┘

Intersection = The overlapping region (░░░)
Union = Total area covered by BOTH boxes (everything inside any box)
```

### IoU Values

IoU ranges from **0 to 1**:

| IoU Value | Meaning |
|-----------|---------|
| 1.0 | Perfect overlap (identical boxes) |
| 0.75 | Excellent match |
| 0.5 | Good match (common threshold) |
| 0.25 | Poor match |
| 0.0 | No overlap at all |

### Calculating IoU Step by Step

```python
def calculate_iou(box_a, box_b):
    """
    Calculate IoU between two boxes.
    Boxes are in format: (x1, y1, x2, y2)
    """
    # Step 1: Find intersection coordinates
    inter_x1 = max(box_a[0], box_b[0])  # Rightmost left edge
    inter_y1 = max(box_a[1], box_b[1])  # Bottommost top edge
    inter_x2 = min(box_a[2], box_b[2])  # Leftmost right edge
    inter_y2 = min(box_a[3], box_b[3])  # Topmost bottom edge

    # Step 2: Calculate intersection area
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height

    # Step 3: Calculate individual box areas
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    # Step 4: Calculate union (avoid double-counting intersection)
    union = area_a + area_b - intersection

    # Step 5: Calculate IoU
    if union == 0:
        return 0.0
    return intersection / union
```

### Worked Example

```
Ground Truth box: (100, 100, 200, 200)
Prediction box:   (110, 110, 220, 220)

Step 1: Find intersection
- inter_x1 = max(100, 110) = 110
- inter_y1 = max(100, 110) = 110
- inter_x2 = min(200, 220) = 200
- inter_y2 = min(200, 220) = 200

Step 2: Intersection area
- width = 200 - 110 = 90
- height = 200 - 110 = 90
- intersection = 90 × 90 = 8,100 px²

Step 3: Individual areas
- area_a = 100 × 100 = 10,000 px²
- area_b = 110 × 110 = 12,100 px²

Step 4: Union
- union = 10,000 + 12,100 - 8,100 = 14,000 px²

Step 5: IoU
- IoU = 8,100 / 14,000 = 0.578 (about 58%)
```

### Why IoU Matters

IoU is the foundation of object detection evaluation:
1. **Determines correctness**: Is a prediction "correct"?
2. **Threshold-based**: Different thresholds mean different standards
3. **Used in training**: Helps the model learn better boxes
4. **Benchmark metric**: Allows comparing different models

---

## 6. Mean Average Precision (mAP)

### From IoU to Detection Quality

IoU tells us about one prediction, but we need to evaluate the **entire model** across **many images**.

### True Positives, False Positives, False Negatives

For each prediction, we classify it based on IoU:

| Term | Definition | Example |
|------|------------|---------|
| **True Positive (TP)** | Correct detection (IoU ≥ threshold) | Found a ball that exists |
| **False Positive (FP)** | Wrong detection (IoU < threshold or no match) | "Found" a ball that isn't there |
| **False Negative (FN)** | Missed detection | Didn't find a ball that exists |

### The IoU Threshold

The threshold determines how strict we are:

```
Prediction IoU = 0.55

At threshold 0.50: IoU ≥ 0.50? Yes → True Positive ✓
At threshold 0.75: IoU ≥ 0.75? No  → False Positive ✗
```

**The same prediction can be TP or FP depending on the threshold!**

### Common Thresholds

| Metric | Threshold | Meaning |
|--------|-----------|---------|
| mAP@0.50 | 0.50 | Lenient - box must overlap at least 50% |
| mAP@0.75 | 0.75 | Strict - box must overlap at least 75% |
| mAP@0.50:0.95 | 0.50 to 0.95 | Average across multiple thresholds |

### Precision and Recall

**Precision**: Of all predictions made, what fraction were correct?
```
                True Positives
Precision = ─────────────────────────────
            True Positives + False Positives

"When the model says 'golf ball', how often is it right?"
```

**Recall**: Of all actual objects, what fraction did we find?
```
                True Positives
Recall = ─────────────────────────────
         True Positives + False Negatives

"Of all the golf balls in the images, how many did we find?"
```

### The Precision-Recall Trade-off

```
High Confidence Threshold (e.g., 0.9):
- Only report very confident detections
- High precision (few false alarms)
- Low recall (miss many objects)

Low Confidence Threshold (e.g., 0.1):
- Report almost everything
- Low precision (many false alarms)
- High recall (find most objects)
```

### Average Precision (AP)

AP summarizes the precision-recall curve for one class:

```
Recall:    0.0  0.1  0.2  0.3  0.4  0.5  0.6  0.7  0.8  0.9  1.0
Precision: 1.0  1.0  0.95 0.90 0.85 0.80 0.70 0.55 0.40 0.20 0.10

AP = Area under the precision-recall curve
```

### Mean Average Precision (mAP)

mAP is the mean of AP across all classes:

```
Class 1 (golf_ball): AP = 0.85
Class 2 (golf_club): AP = 0.72
Class 3 (golfer):    AP = 0.91

mAP = (0.85 + 0.72 + 0.91) / 3 = 0.827
```

For single-class detection (like our golf ball project), mAP = AP.

### Interpreting mAP Scores

| mAP Range | Quality |
|-----------|---------|
| 0.90+ | Excellent |
| 0.75-0.90 | Good |
| 0.50-0.75 | Moderate |
| Below 0.50 | Needs improvement |

---

## 7. Data Augmentation

### Why Augment Data?

Deep learning models are data-hungry. More training data = better model. But collecting and labeling data is expensive!

**Augmentation** creates new training samples by transforming existing images:

```
Original image → Apply transformations → Multiple "new" images
     1 image   →  flip, rotate, etc.  → 10+ variations
```

### Benefits of Augmentation

1. **More training data** without collecting new images
2. **Better generalization**: Model sees more variety
3. **Robustness**: Model handles real-world variations
4. **Reduced overfitting**: Harder to memorize training data

### Two Types of Augmentation

#### Photometric Augmentations (Pixel Changes)

These change **pixel values** but not the image structure. Bounding boxes stay the same!

| Augmentation | What It Does | Real-World Scenario |
|--------------|--------------|---------------------|
| **Brightness** | Lighter/darker | Sunny vs. cloudy day |
| **Contrast** | More/less difference between light and dark | Different cameras |
| **Blur** | Soften the image | Motion, out of focus |
| **Noise** | Add random grain | Low-light cameras |
| **Color shift** | Change color balance | Different lighting |

```python
# Brightness: Add/subtract from all pixels
def apply_brightness(image, delta=30):
    # delta > 0: brighter, delta < 0: darker
    return cv2.convertScaleAbs(image, alpha=1, beta=delta)

# Contrast: Multiply pixel differences from mean
def apply_contrast(image, alpha=1.5):
    # alpha > 1: more contrast, alpha < 1: less contrast
    mean = 128
    return cv2.convertScaleAbs(image, alpha=alpha, beta=mean*(1-alpha))

# Gaussian Blur: Average neighboring pixels
def apply_blur(image, kernel_size=5):
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
```

#### Geometric Augmentations (Spatial Changes)

These change the **position and size** of pixels. **Bounding boxes must be transformed too!**

| Augmentation | What It Does | Bbox Change |
|--------------|--------------|-------------|
| **Horizontal flip** | Mirror left-right | x coordinates flip |
| **Rotation** | Turn the image | Corners rotate, re-calculate box |
| **Scale** | Zoom in/out | Box scales proportionally |
| **Translation** | Shift image | Box shifts same amount |
| **Crop** | Take a portion | Box may be clipped or removed |

### Critical: Transforming Bounding Boxes

When you geometrically augment an image, you **MUST** update the bounding boxes!

```python
def apply_horizontal_flip(image, bboxes):
    """Flip image and update bounding boxes."""
    height, width = image.shape[:2]

    # Flip the image
    flipped_image = cv2.flip(image, 1)  # 1 = horizontal flip

    # Flip each bounding box
    new_bboxes = []
    for (x1, y1, x2, y2) in bboxes:
        # Mirror x coordinates around image center
        new_x1 = width - x2
        new_x2 = width - x1
        new_bboxes.append((new_x1, y1, new_x2, y2))

    return flipped_image, new_bboxes
```

### Augmentation Pipeline Example

```python
import random

def augment_training_sample(image, bboxes):
    """Apply random augmentations to a training sample."""

    # Photometric (50% chance each)
    if random.random() > 0.5:
        image = apply_brightness(image, random.randint(-30, 30))

    if random.random() > 0.5:
        image = apply_contrast(image, random.uniform(0.8, 1.2))

    if random.random() > 0.5:
        image = apply_blur(image, random.choice([3, 5, 7]))

    # Geometric (50% chance each)
    if random.random() > 0.5:
        image, bboxes = apply_horizontal_flip(image, bboxes)

    if random.random() > 0.5:
        scale = random.uniform(0.8, 1.2)
        image, bboxes = apply_scale(image, bboxes, scale)

    return image, bboxes
```

### Testing Augmentation Robustness

Augmentation also helps us **test** model robustness:

```
Original image → Model → Confidence: 0.95 ✓
Blurred image  → Model → Confidence: 0.82 ✓ (slight drop, OK)
Very dark      → Model → Confidence: 0.31 ✗ (big drop, problem!)
```

If confidence drops significantly with certain augmentations, we should add more of those to training data!

---

## 8. Model Inference

### What is Inference?

**Training**: Teaching the model using labeled data
**Inference**: Using the trained model to make predictions on new images

```
Training (done once):
[Images + Labels] → Neural Network → Learned Weights

Inference (ongoing):
[New Image] → Neural Network (with learned weights) → Predictions
```

### How Object Detection Models Work

At a high level:

1. **Input**: Image (e.g., 640x640 pixels)
2. **Feature Extraction**: Model learns to recognize patterns
3. **Detection Head**: Predicts boxes and classes
4. **Output**: List of detections with confidence scores

```
Input Image (640x640)
        ↓
┌─────────────────────┐
│   Neural Network    │
│   (YOLO, etc.)      │
│                     │
│ Learns features:    │
│ - Edges             │
│ - Shapes            │
│ - Textures          │
│ - Objects           │
└─────────────────────┘
        ↓
Predictions:
- Box 1: (x, y, w, h), class="golf_ball", confidence=0.94
- Box 2: (x, y, w, h), class="golf_ball", confidence=0.67
```

### Confidence Scores

Each prediction has a **confidence score** (0 to 1):

```
Confidence = P(object exists) × P(correct class) × P(good localization)
```

| Confidence | Interpretation |
|------------|----------------|
| 0.95+ | Very confident |
| 0.70-0.95 | Confident |
| 0.50-0.70 | Moderate |
| Below 0.50 | Low confidence |

### Confidence Threshold

We filter predictions by confidence:

```python
def filter_predictions(predictions, threshold=0.5):
    """Keep only predictions above confidence threshold."""
    return [p for p in predictions if p['confidence'] >= threshold]
```

**High threshold** (0.8): Fewer detections, but more reliable
**Low threshold** (0.3): More detections, but more false positives

### Non-Maximum Suppression (NMS)

Models often predict multiple overlapping boxes for the same object. **NMS** removes duplicates:

```
Before NMS:                     After NMS:
┌──────────┐                    ┌──────────┐
│┌────────┐│                    │          │
││   ⚪   ││  (3 overlapping    │    ⚪    │  (1 best box)
│└────────┘│   boxes)           │          │
└──────────┘                    └──────────┘
```

How NMS works:
1. Sort predictions by confidence (highest first)
2. Keep the highest confidence box
3. Remove all boxes that overlap too much with it (IoU > threshold)
4. Repeat for remaining boxes

### Using Roboflow Inference

In this project, we use the Roboflow Inference SDK:

```python
from inference_sdk import InferenceHTTPClient

# Initialize client
client = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="YOUR_API_KEY"
)

# Run inference
result = client.infer(image, model_id="golf-ball-tracker/7")

# Process results
for prediction in result['predictions']:
    x = prediction['x']           # Center x
    y = prediction['y']           # Center y
    width = prediction['width']   # Box width
    height = prediction['height'] # Box height
    confidence = prediction['confidence']
    class_name = prediction['class']
```

### Visualizing Predictions

```python
import cv2

def draw_predictions(image, predictions):
    """Draw bounding boxes on image."""
    for pred in predictions:
        # Convert center format to corner format
        x1 = int(pred['x'] - pred['width'] / 2)
        y1 = int(pred['y'] - pred['height'] / 2)
        x2 = int(pred['x'] + pred['width'] / 2)
        y2 = int(pred['y'] + pred['height'] / 2)

        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw label
        label = f"{pred['class']}: {pred['confidence']:.2f}"
        cv2.putText(image, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return image
```

---

## 9. Putting It All Together

### The Complete Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                     TRAINING PHASE                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Collect Images                                               │
│     ↓                                                            │
│  2. Label with Bounding Boxes (YOLO format)                      │
│     ↓                                                            │
│  3. Augment Data (brightness, flip, rotate, etc.)                │
│     ↓                                                            │
│  4. Train Model (learns to detect golf balls)                    │
│     ↓                                                            │
│  5. Evaluate with mAP (measure accuracy)                         │
│     ↓                                                            │
│  6. Iterate (improve until satisfied)                            │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                     INFERENCE PHASE                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Load trained model                                           │
│     ↓                                                            │
│  2. Input new image                                              │
│     ↓                                                            │
│  3. Model predicts bounding boxes + confidence                   │
│     ↓                                                            │
│  4. Filter by confidence threshold                               │
│     ↓                                                            │
│  5. Apply Non-Maximum Suppression                                │
│     ↓                                                            │
│  6. Return final detections                                      │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### How This Project's Components Connect

```
┌─────────────────────────────────────────────────────────────────┐
│                        Dataset Explorer                          │
│  • Load images from data/raw/train                               │
│  • Parse YOLO annotation files                                   │
│  • Convert normalized coords → pixel coords                      │
│  • Visualize bounding boxes                                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        IoU Calculator                            │
│  • Input two bounding boxes                                      │
│  • Calculate intersection area                                   │
│  • Calculate union area                                          │
│  • Compute IoU = intersection / union                            │
│  • Show TP/FP at different thresholds                            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                       Augmentation Lab                           │
│  • Apply photometric transforms (brightness, blur)               │
│  • Apply geometric transforms (scale, translate)                 │
│  • Update bounding boxes for geometric transforms                │
│  • Compare original vs augmented                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        Live Inference                            │
│  • Send image to Roboflow API                                    │
│  • Receive predictions with confidence scores                    │
│  • Draw predicted bounding boxes                                 │
│  • Test robustness with augmentations                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## 10. Hands-On Exercises

### Exercise 1: Understanding YOLO Format

Given this YOLO annotation for a 640x480 image:
```
0 0.25 0.5 0.1 0.15
```

**Questions:**
1. What is the class ID?
2. What are the center coordinates in pixels?
3. What is the box width and height in pixels?
4. What are the corner coordinates (x1, y1, x2, y2)?

<details>
<summary>Click for answers</summary>

1. Class ID = 0
2. Center: x = 0.25 × 640 = 160px, y = 0.5 × 480 = 240px
3. Width = 0.1 × 640 = 64px, Height = 0.15 × 480 = 72px
4. Corners:
   - x1 = 160 - 32 = 128
   - y1 = 240 - 36 = 204
   - x2 = 160 + 32 = 192
   - y2 = 240 + 36 = 276
</details>

### Exercise 2: Calculate IoU

Two bounding boxes:
- Box A: (0, 0, 100, 100)
- Box B: (50, 50, 150, 150)

**Calculate the IoU step by step.**

<details>
<summary>Click for answer</summary>

1. Intersection:
   - x1 = max(0, 50) = 50
   - y1 = max(0, 50) = 50
   - x2 = min(100, 150) = 100
   - y2 = min(100, 150) = 100
   - Area = (100-50) × (100-50) = 50 × 50 = 2,500

2. Individual areas:
   - Box A = 100 × 100 = 10,000
   - Box B = 100 × 100 = 10,000

3. Union = 10,000 + 10,000 - 2,500 = 17,500

4. IoU = 2,500 / 17,500 = 0.143 (about 14%)

This is a poor overlap!
</details>

### Exercise 3: TP or FP?

A model predicts a box with IoU = 0.62 compared to ground truth.

**Is this a True Positive or False Positive at:**
1. mAP@0.50?
2. mAP@0.75?

<details>
<summary>Click for answer</summary>

1. mAP@0.50: IoU 0.62 ≥ 0.50 → **True Positive**
2. mAP@0.75: IoU 0.62 < 0.75 → **False Positive**

The same detection is counted differently depending on the threshold!
</details>

### Exercise 4: Augmentation Effect

If you horizontally flip an image that is 640 pixels wide, and there's a bounding box at:
- (x1=100, y1=50, x2=200, y2=150)

**What are the new coordinates after flipping?**

<details>
<summary>Click for answer</summary>

For horizontal flip:
- new_x1 = width - old_x2 = 640 - 200 = 440
- new_x2 = width - old_x1 = 640 - 100 = 540
- y values stay the same

New box: (440, 50, 540, 150)
</details>

### Exercise 5: Confidence Filtering

A model returns these predictions:
```
Prediction 1: confidence = 0.92
Prediction 2: confidence = 0.45
Prediction 3: confidence = 0.78
Prediction 4: confidence = 0.33
Prediction 5: confidence = 0.61
```

**Which predictions are kept with a confidence threshold of 0.5?**

<details>
<summary>Click for answer</summary>

Keep predictions with confidence ≥ 0.5:
- Prediction 1: 0.92 ≥ 0.5 ✓ Keep
- Prediction 2: 0.45 < 0.5 ✗ Remove
- Prediction 3: 0.78 ≥ 0.5 ✓ Keep
- Prediction 4: 0.33 < 0.5 ✗ Remove
- Prediction 5: 0.61 ≥ 0.5 ✓ Keep

3 predictions kept, 2 filtered out.
</details>

---

## Glossary

| Term | Definition |
|------|------------|
| **Annotation** | Labels describing objects in an image (class + bounding box) |
| **Bounding Box** | Rectangle that surrounds an object |
| **Class ID** | Numeric identifier for object type (0=ball, 1=club, etc.) |
| **Confidence** | Model's certainty about a prediction (0 to 1) |
| **Ground Truth** | The correct/actual annotations (human-labeled) |
| **Inference** | Using a trained model to make predictions |
| **IoU** | Intersection over Union - measures box overlap |
| **mAP** | Mean Average Precision - overall detection accuracy |
| **NMS** | Non-Maximum Suppression - removes duplicate detections |
| **Normalization** | Converting values to 0-1 range |
| **Photometric** | Relating to light/color (brightness, contrast) |
| **Pixel** | Smallest unit of an image |
| **Precision** | Fraction of predictions that are correct |
| **Recall** | Fraction of actual objects that were found |
| **YOLO** | You Only Look Once - object detection architecture/format |

---

## Further Reading

1. **YOLO Papers**: Original YOLO, YOLOv3, YOLOv8 papers
2. **Roboflow Blog**: Practical tutorials on object detection
3. **OpenCV Documentation**: Image processing functions
4. **PyTorch/Ultralytics**: YOLO implementation details

---

## Code Reference

All concepts in this document are implemented in the project:

| Concept | File | Key Functions |
|---------|------|---------------|
| YOLO Parsing | `utils/parser.py` | `parse_yolo_annotation()`, `denormalize_bbox()` |
| IoU Calculation | `utils/metrics.py` | `calculate_iou()`, `classify_detection()` |
| Augmentation | `utils/augmentation.py` | `apply_brightness()`, `apply_scale()`, etc. |
| Inference | `utils/inference.py` | `GolfBallInference.predict()` |
| Visualization | `utils/visualization.py` | `draw_bboxes()`, `draw_iou_overlay()` |

**Happy Learning!**
