# SAM3 Reference Guide for Mac Development

> **Document Purpose**: Comprehensive reference for developing SAM3 applications on Mac.
> **Last Updated**: December 2024
> **Status**: Working on CPU, MPS not yet supported

---

## 1. What is SAM3?

**SAM3** (Segment Anything Model 3) is Meta's latest foundation model for visual segmentation, released November 2024.

### Key Differences from SAM2

| Feature | SAM2 | SAM3 |
|---------|------|------|
| **Text Prompts** | No | **Yes** - natural language |
| **Open Vocabulary** | No | **270K concepts** |
| **Parameters** | ~224M (Large) | **848M** |
| **Model Size** | ~224MB | **~3.5GB** |
| **Architecture** | Hiera | DETR + presence token |
| **Prompt Types** | Points, boxes, masks | Text, points, boxes, masks |

### Core Capabilities

1. **Text-based segmentation**: Say "yellow school bus" and it finds all instances
2. **Open vocabulary**: Understands 270K+ concepts without training
3. **Multi-object detection**: Finds multiple instances of the same concept
4. **Geometric prompts**: Refine with positive/negative bounding boxes
5. **Video tracking**: Track objects across frames (via video model)
6. **Confidence scoring**: Each detection has a confidence score

---

## 2. Installation on Mac

### Prerequisites

```bash
# Python 3.12+ required
python3 --version  # Should be 3.12+

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch (CPU version for Mac compatibility)
pip install torch torchvision torchaudio

# Install dependencies
pip install gradio pillow numpy huggingface_hub
```

### Hugging Face Authentication (Required)

SAM3 is a **gated model**. You must:

1. Create account at https://huggingface.co
2. Go to https://huggingface.co/facebook/sam3
3. Accept the license agreement
4. Create access token at https://huggingface.co/settings/tokens
5. Login:

```bash
huggingface-cli login
# Enter your token when prompted
```

### Clone SAM3 Repository

```bash
git clone https://github.com/facebookresearch/sam3.git sam3
```

### Directory Structure

```
sam3_webcam/
├── .venv/                 # Virtual environment
├── sam3/                  # Cloned SAM3 repo
│   └── sam3/
│       ├── model_builder.py
│       ├── model/
│       │   ├── sam3_image_processor.py  # Main processor class
│       │   ├── sam3_image.py
│       │   └── geometry_encoders.py     # PATCHED for Mac
│       └── assets/
│           └── bpe_simple_vocab_16e6.txt.gz  # Tokenizer
├── checkpoints/           # Model weights (auto-downloaded)
├── webcam_app.py          # Gradio application
└── SAM3_REFERENCE.md      # This file
```

---

## 3. Mac Compatibility Issues & Fixes

### CRITICAL: MPS (Apple Silicon GPU) Not Supported

SAM3 has multiple MPS incompatibilities. **Use CPU for now.**

#### Issue 1: `grid_sample` crashes with empty tensors
```python
# Error: RuntimeError: [srcBuf length] > 0 INTERNAL ASSERT FAILED
# Location: geometry_encoders.py line 616
```

**Workaround**: Patch `torch.nn.functional.grid_sample`:
```python
_original_grid_sample = torch.nn.functional.grid_sample

def _patched_grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
    if input.numel() == 0 or grid.numel() == 0:
        batch_size = input.shape[0]
        channels = input.shape[1]
        out_h = grid.shape[1]
        out_w = grid.shape[2]
        return torch.zeros(batch_size, channels, out_h, out_w,
                          dtype=input.dtype, device=input.device)
    return _original_grid_sample(input, grid, mode, padding_mode, align_corners)

torch.nn.functional.grid_sample = _patched_grid_sample
```

#### Issue 2: `pin_memory()` is CUDA-only
```python
# Error: RuntimeError: Attempted to set storage of tensor on device "cpu" to "mps:0"
# Location: geometry_encoders.py line 659
```

**Fix**: Patch `sam3/sam3/model/geometry_encoders.py` line 658-659:
```python
# BEFORE (broken):
scale = torch.tensor([W, H, W, H], dtype=boxes_xyxy.dtype)
scale = scale.pin_memory().to(device=boxes_xyxy.device, non_blocking=True)

# AFTER (fixed):
scale = torch.tensor([W, H, W, H], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
```

#### Issue 3: `_assert_async` not implemented on MPS
```python
# Error: NotImplementedError: 'aten::_assert_async' not implemented for MPS
```

**Workaround**: Set environment variable (causes other issues):
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python app.py
```

#### Issue 4: Device mismatches in decoder
Even with fallbacks, tensors end up on different devices.

**Conclusion**: Use `DEVICE = "cpu"` until Meta adds MPS support.

### Triton Mock (Required on Mac)

SAM3 imports `triton` which is CUDA-only. Mock it:

```python
from types import ModuleType

class LazyMock(ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__name__ = name
        self.__file__ = f"/tmp/{name}.py"
        self.__path__ = []
    def __getattr__(self, name):
        if name in ("__file__", "__path__"): return getattr(self, name)
        if name == "__all__": return []
        new_mock = LazyMock(f"{self.__name__}.{name}")
        setattr(self, name, new_mock)
        return new_mock
    def __call__(self, *args, **kwargs):
        if args and callable(args[0]): return args[0]
        return self

def setup_mocks():
    triton = LazyMock("triton")
    triton.jit = lambda *args, **kwargs: (lambda x: x) if not args or not callable(args[0]) else args[0]
    triton.autotune = lambda **kwargs: lambda x: x
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = triton.language
    sys.modules["triton.backends"] = triton.backends
    sys.modules["triton.backends.compiler"] = triton.backends.compiler

    class CustomFinder:
        def find_spec(self, fullname, path, target=None):
            if fullname in ("triton", "decord") or fullname.startswith(("triton.", "decord.")):
                from importlib.machinery import ModuleSpec
                return ModuleSpec(name=fullname, loader=CustomLoader())
            return None
    class CustomLoader:
        def create_module(self, spec): return LazyMock(spec.name)
        def exec_module(self, module): pass
    sys.meta_path.insert(0, CustomFinder())

setup_mocks()  # Call BEFORE importing sam3
```

---

## 4. SAM3 API Reference

### Loading the Model

```python
import sys
sys.path.insert(0, 'sam3')  # Add sam3 to path

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# Build model (downloads weights on first run, ~3.5GB)
model = build_sam3_image_model(
    device="cpu",           # "cpu" or "cuda" (NOT "mps")
    load_from_HF=True,      # Auto-download from Hugging Face
    bpe_path="sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
    eval_mode=True,         # Set to evaluation mode
)

# Create processor
processor = Sam3Processor(
    model,
    device="cpu",
    resolution=1008,        # Default resolution
    confidence_threshold=0.5,
)
```

### Basic Text-Based Segmentation

```python
from PIL import Image

# Load image
image = Image.open("photo.jpg").convert("RGB")

# Step 1: Encode image (slow, ~3-4s on CPU)
state = processor.set_image(image)

# Step 2: Run text prompt (fast, ~0.6s on CPU)
output = processor.set_text_prompt(state=state, prompt="person")

# Output contains:
# - output["masks"]: torch.Tensor, shape [N, 1, H, W], boolean masks
# - output["boxes"]: torch.Tensor, shape [N, 4], bounding boxes [x1, y1, x2, y2]
# - output["scores"]: torch.Tensor, shape [N], confidence scores
# - output["masks_logits"]: torch.Tensor, raw logits before thresholding
```

### Multiple Prompts on Same Image

```python
# Encode image once
state = processor.set_image(image)

# Run multiple prompts efficiently (reuses image encoding)
for prompt in ["person", "car", "dog", "tree"]:
    output = processor.set_text_prompt(state=state, prompt=prompt)
    print(f"{prompt}: found {len(output['scores'])} instances")
```

### Geometric Prompts (Boxes)

```python
# Add a positive box (include this region)
# Box format: [center_x, center_y, width, height] normalized to [0, 1]
output = processor.add_geometric_prompt(
    box=[0.5, 0.5, 0.3, 0.3],  # Center of image, 30% width/height
    label=True,                 # True = positive (include), False = negative (exclude)
    state=state,
)

# Combine text + negative box (find "handle" but exclude oven handle)
state = processor.set_image(image)
output = processor.set_text_prompt(state=state, prompt="handle")
output = processor.add_geometric_prompt(
    box=[0.2, 0.4, 0.2, 0.1],  # Exclude this region
    label=False,
    state=state,
)
```

### Adjusting Confidence Threshold

```python
# Change threshold (default is 0.5)
processor.confidence_threshold = 0.7

# Or use method (re-filters existing results)
state = processor.set_confidence_threshold(0.3, state=state)
```

### Reset Prompts

```python
# Clear all prompts but keep image encoding
processor.reset_all_prompts(state)
```

---

## 5. Working with Results

### Extracting Masks

```python
import numpy as np

output = processor.set_text_prompt(state=state, prompt="cat")

# Get masks as numpy arrays
masks = output["masks"].cpu().numpy()  # Shape: [N, 1, H, W]

for i, mask in enumerate(masks):
    mask_2d = mask.squeeze()  # Shape: [H, W]
    # mask_2d is boolean: True where object is, False elsewhere

    # Convert to uint8 for image operations
    mask_uint8 = (mask_2d * 255).astype(np.uint8)
```

### Creating Mask Overlays

```python
from PIL import Image
import numpy as np

def create_overlay(image, masks, color=(0, 255, 0), alpha=100):
    """Overlay masks on image with transparency."""
    result = image.convert("RGBA")
    overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))

    for mask in masks:
        mask_2d = mask.squeeze()
        if isinstance(mask_2d, torch.Tensor):
            mask_2d = mask_2d.cpu().numpy()

        if np.any(mask_2d):
            mask_uint8 = (mask_2d > 0.5).astype(np.uint8) * 255
            color_layer = Image.new("RGBA", result.size, (*color, alpha))
            overlay.paste(color_layer, (0, 0), Image.fromarray(mask_uint8, "L"))

    return Image.alpha_composite(result, overlay).convert("RGB")
```

### Getting Bounding Boxes

```python
output = processor.set_text_prompt(state=state, prompt="person")

boxes = output["boxes"].cpu().numpy()  # Shape: [N, 4]
scores = output["scores"].cpu().numpy()  # Shape: [N]

for i, (box, score) in enumerate(zip(boxes, scores)):
    x1, y1, x2, y2 = box
    print(f"Detection {i}: box=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}), confidence={score:.2f}")
```

---

## 6. Performance Characteristics

### CPU Performance (Apple Silicon M-series)

| Operation | Time | Notes |
|-----------|------|-------|
| Model load (first time) | ~30s | Downloads 3.5GB weights |
| Model load (cached) | ~10s | From HF cache |
| `set_image()` | 3-5s | Encodes image through ViT |
| `set_text_prompt()` | 0.5-1s | Runs decoder |
| `add_geometric_prompt()` | 0.3-0.5s | Incremental |

### Memory Usage

- Model weights: ~3.5GB
- Runtime memory: ~6-8GB recommended
- Peak during inference: ~4-5GB

### Optimization Tips

1. **Reuse image encoding**: Call `set_image()` once, run multiple prompts
2. **Batch if possible**: Process multiple images in sequence
3. **Lower resolution**: Resize large images before processing
4. **Adjust threshold**: Higher threshold = fewer detections = faster post-processing

---

## 7. Video Model (Future Work)

SAM3 includes a video model for tracking objects across frames.

```python
from sam3.model_builder import build_sam3_video_model

# Build video model
video_model = build_sam3_video_model(
    device="cpu",
    load_from_HF=True,
    apply_temporal_disambiguation=True,
)

# Video inference requires frame-by-frame processing
# See: sam3/sam3/model/sam3_video_predictor.py
```

**Note**: Video model is more complex and has additional MPS issues.

---

## 8. Potential Applications

### For SAR/Emergency Response

1. **Person detection**: Find people in aerial/drone footage
2. **Vehicle detection**: Locate vehicles in search area
3. **Object tracking**: Track moving subjects across video frames
4. **Terrain analysis**: Segment different terrain types
5. **Equipment detection**: Find specific gear or markers

### General Applications

1. **Photo editing**: Select objects by description
2. **Inventory counting**: Count specific items
3. **Quality inspection**: Find defects by description
4. **Medical imaging**: Segment anatomical structures
5. **Autonomous systems**: Real-time object detection

---

## 9. Code Templates

### Minimal Working Example

```python
import sys
sys.path.insert(0, 'sam3')

# Setup mocks (see Section 3)
setup_mocks()

import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# Load model
model = build_sam3_image_model(device="cpu", load_from_HF=True)
processor = Sam3Processor(model, device="cpu")

# Process image
image = Image.open("test.jpg").convert("RGB")
state = processor.set_image(image)
output = processor.set_text_prompt(state=state, prompt="person")

print(f"Found {len(output['scores'])} people")
```

### Gradio Web App Template

See `webcam_app.py` for a complete working example.

### Batch Processing Template

```python
from pathlib import Path

def process_folder(folder_path, prompt, output_folder):
    """Process all images in a folder."""
    folder = Path(folder_path)
    output = Path(output_folder)
    output.mkdir(exist_ok=True)

    for img_path in folder.glob("*.jpg"):
        image = Image.open(img_path).convert("RGB")
        state = processor.set_image(image)
        result = processor.set_text_prompt(state=state, prompt=prompt)

        if len(result["scores"]) > 0:
            overlay = create_overlay(image, result["masks"])
            overlay.save(output / f"{img_path.stem}_segmented.jpg")
            print(f"{img_path.name}: {len(result['scores'])} detections")
```

---

## 10. Troubleshooting

### "No module named 'sam3'"
```python
sys.path.insert(0, 'sam3')  # Add before importing
```

### "No module named 'triton'"
Run `setup_mocks()` before importing sam3.

### "401 Unauthorized" from Hugging Face
```bash
huggingface-cli login
# Make sure you've accepted the license at huggingface.co/facebook/sam3
```

### "RuntimeError: MPS" errors
Set `DEVICE = "cpu"` - MPS is not supported.

### Out of memory
- Close other applications
- Reduce image resolution
- Use smaller batch sizes

### Slow inference
- First run downloads weights (~3.5GB)
- CPU is inherently slower than GPU
- Reuse `state` for multiple prompts on same image

---

## 11. Resources

- **GitHub**: https://github.com/facebookresearch/sam3
- **Paper**: "SAM 3: Segment Anything with Concepts"
- **Hugging Face**: https://huggingface.co/facebook/sam3
- **Original SAM**: https://segment-anything.com/

---

## 12. File Checksums (for verification)

After patching, these files should be modified:
- `sam3/sam3/model/geometry_encoders.py` - pin_memory fix

The webcam app patches `grid_sample` at runtime (no file changes needed).

---

*Document created from debugging session. SAM3 is new (Nov 2024) and Mac support may improve in future releases.*
