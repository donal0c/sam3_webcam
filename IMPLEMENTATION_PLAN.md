# SAM3 Learning Implementation Plan

> **Created**: December 31, 2024
> **Target**: M4 Mac (Apple Silicon)
> **Goal**: Progressively learn all SAM3 capabilities through hands-on implementation

---

## Summary

**6 implementation tiers** to learn all SAM3 capabilities on M4 Mac.

| Tier | Feature | Hours | Status |
|------|---------|-------|--------|
| 1 | Confidence, boxes, colors | 1-2h | Pending |
| 2 | Multi-prompt segmentation | 2-3h | Pending |
| 3 | Interactive box prompts | 3-4h | Pending |
| 4 | Batch processing & export | 4-5h | Pending |
| 5 | Video tracking (with patches) | 6-8h | Pending |
| 6 | Agent Mode (LLM integration) | 6-8h | Pending |

**Total estimated effort**: ~25-30 hours

---

## Mac/M4 Compatibility Research

### Key Finding: ALL 6 TIERS ARE ACHIEVABLE

| Tier | Feature | Mac Compatible | Notes |
|------|---------|----------------|-------|
| 1 | Confidence, boxes, colors | ✅ Yes | Uses existing CPU image model |
| 2 | Multi-prompt segmentation | ✅ Yes | State reuse pattern |
| 3 | Interactive box prompts | ✅ Yes | Coordinate conversion only |
| 4 | Batch processing & export | ✅ Yes | File I/O + existing model |
| 5 | Video tracking | ✅ Yes | **Requires patches** (see below) |
| 6 | Agent Mode | ✅ Yes | Needs external LLM API key |

### Video Tracking Research (Tier 5)

**Initial concern**: SAM3 video model has hardcoded CUDA requirements:
```python
@torch.autocast(device_type="cuda", dtype=torch.bfloat16)
if self.device.type != "cuda":
    raise RuntimeError(f"The model must be on CUDA...")
```

**Resolution**: SAM2 already solved this! PRs #192, #495, #567 provide the pattern.

**Patches required** (~6 files in `sam3/sam3/model/`):

| File | Issue | Fix |
|------|-------|-----|
| `sam3_video_inference.py` | `@torch.autocast(device_type="cuda")` | Device-aware autocast |
| `sam3_tracking_predictor.py` | CUDA context manager | Conditional autocast |
| `sam3_tracker_base.py` | `.pin_memory()` | Remove (like geometry_encoders.py) |
| `decoder.py` | CUDA autocast | Device-aware |
| `transformer.py` | dtype mismatch in attention | Align q/k/v dtypes |
| `io_utils.py` | `.cuda()` calls | `.to(device)` |

**Runtime monkey-patch approach** (add to webcam_app.py before SAM3 imports):

```python
import functools

# Safe autocast wrapper for non-CUDA devices
_original_autocast = torch.autocast

class DeviceSafeAutocast:
    def __init__(self, device_type="cuda", dtype=torch.bfloat16, **kwargs):
        self.enabled = device_type == "cuda" and torch.cuda.is_available()
        self._context = _original_autocast(device_type, dtype=dtype, **kwargs) if self.enabled else None

    def __enter__(self):
        return self._context.__enter__() if self._context else self

    def __exit__(self, *args):
        return self._context.__exit__(*args) if self._context else None

    def __call__(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper

torch.autocast = DeviceSafeAutocast

# Safe pin_memory (disable on non-CUDA)
torch.Tensor.pin_memory = lambda self, device=None: self

# Safe scaled_dot_product_attention with dtype alignment
import torch.nn.functional as F
_original_sdpa = F.scaled_dot_product_attention

def safe_scaled_dot_product_attention(query, key, value, **kwargs):
    if query.dtype != key.dtype:
        key = key.to(dtype=query.dtype)
    if query.dtype != value.dtype:
        value = value.to(dtype=query.dtype)
    return _original_sdpa(query, key, value, **kwargs)

F.scaled_dot_product_attention = safe_scaled_dot_product_attention
```

**Performance expectations**:
- MPS: ~3-5x slower than CUDA, much faster than CPU
- CPU: Works but very slow (~10-30x slower)
- May have slight numerical differences (acceptable for learning)

---

## Tier 1: Enhanced Visualization & Confidence Control

**SAM3 Concepts Learned**:
- Understanding that SAM3 returns multiple outputs: masks, boxes, scores
- Confidence threshold affects detection sensitivity
- Score filtering without re-running inference

**Changes to webcam_app.py**:
1. Add confidence slider (0.1-0.9, default 0.5)
2. Add "Show Bounding Boxes" checkbox
3. Per-mask colors instead of single green overlay
4. Enhanced status showing per-detection scores

**API Methods**:
```python
# Set threshold
state = sam.processor.set_confidence_threshold(threshold, state)

# Access outputs
output = sam.processor.set_text_prompt(state=state, prompt=prompt)
masks = output["masks"]   # [N, 1, H, W] boolean tensors
boxes = output["boxes"]   # [N, 4] bounding boxes
scores = output["scores"] # [N] confidence scores
```

**Files to modify**: `webcam_app.py`
**Files to reference**: `sam3/sam3/agent/helpers/color_map.py` (20-color palette)

---

## Tier 2: Multi-Prompt Segmentation

**SAM3 Concepts Learned**:
- Image encoding (~4s) can be reused for multiple prompts (~0.6s each)
- State management pattern: encode once, query many times
- Prompt reset for starting fresh

**Changes**:
1. Multi-line prompt input (comma/newline separated)
2. Color legend mapping prompts to colors
3. Results panel showing count per prompt
4. "Image encoded" status indicator

**API Methods**:
```python
# Encode once
state = sam.processor.set_image(image)  # ~4s

# Query multiple times (reuse state)
for prompt in prompts:
    output = sam.processor.set_text_prompt(state=state, prompt=prompt)  # ~0.6s each
    # Accumulate masks with color assignment

# Reset when needed
state = sam.processor.reset_all_prompts(state)
```

---

## Tier 3: Interactive Box Prompts

**SAM3 Concepts Learned**:
- Geometric prompts refine text-based detections
- Positive boxes (label=True) include regions
- Negative boxes (label=False) exclude regions
- Coordinate normalization: pixel → [0,1]

**Changes**:
1. Interactive canvas for drawing boxes on result image
2. Positive (include) / Negative (exclude) toggle
3. "Refine with Box" and "Clear Boxes" buttons
4. Box coordinate display

**API Methods**:
```python
# Convert pixel box [x1, y1, x2, y2] to normalized [cx, cy, w, h]
cx = ((x1 + x2) / 2) / img_width
cy = ((y1 + y2) / 2) / img_height
w = abs(x2 - x1) / img_width
h = abs(y2 - y1) / img_height

# Add geometric prompt
output = sam.processor.add_geometric_prompt(
    box=[cx, cy, w, h],
    label=True,  # True = include, False = exclude
    state=state
)
```

**Files to reference**: `sam3/sam3/model/box_ops.py` (coordinate conversions)

---

## Tier 4: Batch Processing & Export

**SAM3 Concepts Learned**:
- Batch image processing for workflows
- Mask serialization (RLE encoding)
- Practical output formats for downstream use

**Changes**:
1. New "Batch Processing" tab
2. Folder input for source images
3. Export format selector (JSON, PNG masks, overlays)
4. Progress bar and results table

**API Methods**:
```python
import pycocotools.mask as mask_utils

# Process batch
for image_path in image_paths:
    image = Image.open(image_path)
    state = sam.processor.set_image(image)
    output = sam.processor.set_text_prompt(state=state, prompt=prompt)

    # Export as RLE (compact)
    for mask in output["masks"]:
        rle = mask_utils.encode(np.asfortranarray(mask.numpy()))

    # Or export as PNG
    mask_image = Image.fromarray((mask * 255).astype(np.uint8))
    mask_image.save(f"{output_dir}/{stem}_mask.png")
```

---

## Tier 5: Video Tracking

**SAM3 Concepts Learned**:
- Video model architecture (separate from image model)
- Session-based tracking with memory
- Temporal propagation (forward and backward)
- Object persistence across frames

**Prerequisites**: Apply Mac patches (see Research section above)

**Changes**:
1. New "Video Processing" tab
2. Video upload or frame folder input
3. Frame scrubber for initial annotation
4. Track visualization with playback
5. Export tracked video

**API Methods** (from `sam3_video_predictor.py`):
```python
from sam3.model.sam3_video_predictor import Sam3VideoPredictor

# Initialize (after patches applied)
predictor = Sam3VideoPredictor(load_from_HF=True)

# Start session
response = predictor.start_session(video_path)
session_id = response["session_id"]

# Add prompt on frame
predictor.add_prompt(
    session_id=session_id,
    frame_idx=start_frame,
    text=prompt
)

# Propagate through video
for result in predictor.propagate_in_video(
    session_id=session_id,
    propagation_direction="both"  # forward, backward, or both
):
    frame_idx = result["frame_index"]
    masks = result["outputs"]
    # Visualize/save frame

# Cleanup
predictor.close_session(session_id)
```

---

## Tier 6: Agent Mode (LLM Integration)

**SAM3 Concepts Learned**:
- Multi-modal AI reasoning with LLM + vision
- Iterative refinement through conversation
- Complex query understanding ("find the person holding keys")

**Prerequisites**: LLM API key (OpenAI, Claude, etc.)

**Changes**:
1. New "Agent Mode" tab
2. Complex query input (natural language questions)
3. LLM provider selection
4. Reasoning trace display
5. Iterative refinement visualization

**How it works**:
1. User provides image + complex query
2. LLM decides segmentation strategy
3. SAM3 performs segmentation
4. LLM analyzes results
5. Iteratively refines until satisfied

**Files to reference**:
- `sam3/sam3/agent/agent_core.py` - Core agent logic
- `sam3/sam3/agent/client_llm.py` - LLM client interface

---

## Critical Files Reference

| File | Purpose |
|------|---------|
| `webcam_app.py` | Main application (modify this) |
| `sam3/sam3/model/sam3_image_processor.py` | Image processor API |
| `sam3/sam3/model/sam3_video_predictor.py` | Video predictor API |
| `sam3/sam3/agent/helpers/color_map.py` | 20-color palette |
| `sam3/sam3/model/box_ops.py` | Box coordinate utilities |
| `sam3/sam3/agent/agent_core.py` | Agent mode logic |

---

## Existing Patches (Already Applied)

These patches are already in place for the image model:

### 1. Triton Mock (webcam_app.py:8-44)
Mocks the CUDA-only Triton library for Mac compatibility.

### 2. grid_sample Patch (webcam_app.py:47-72)
Handles empty tensors that crash MPS backend.

### 3. geometry_encoders.py Pin Memory (sam3/sam3/model/geometry_encoders.py:658)
```python
# Changed from:
scale = scale.pin_memory().to(device=boxes_xyxy.device, non_blocking=True)
# To:
scale = torch.tensor([W, H, W, H], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
```

---

## Implementation Order

```
Tier 1 → Tier 2 → Tier 3 → Tier 4 → Tier 5 → Tier 6
  ↓         ↓         ↓         ↓         ↓         ↓
Quick    State     Geometric  Batch    Video    Agent
 Win     Reuse     Prompts    Export   Track    Mode
```

Each tier builds on previous learnings. Start with Tier 1 for immediate visual improvement while learning SAM3's output structure.

---

## Progress Tracking

- [x] **Tier 1**: Confidence slider, bounding boxes, per-mask colors
- [x] **Tier 2**: Multi-prompt input, state reuse, color legend
- [x] **Tier 3**: Box drawing canvas, positive/negative boxes
- [x] **Tier 4**: Batch tab, export formats, progress bar
- [x] **Tier 5**: Video patches, tracking UI, frame scrubber
- [ ] **Tier 6**: Agent tab, LLM integration, reasoning trace
