# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SAM3 (Segment Anything Model 3) webcam application built with Gradio. Performs text-based image segmentation using Meta's SAM3 foundation model (November 2024).

**Status**: Working on Mac (CPU-only)

## Quick Start

```bash
# Setup
cd /Users/donalocallaghan/workspace/vibes/sam3_webcam
source .venv/bin/activate

# Run application
python webcam_app.py
# Opens http://localhost:7861
```

## Architecture

### Core Components

1. **webcam_app.py** - Main Gradio application
   - Implements Triton library mocking (CUDA-only dependency)
   - Patches `torch.nn.functional.grid_sample` for empty tensor handling
   - Creates dual-tab UI (Upload/Webcam)
   - Handles segmentation and visualization

2. **sam3/** - Cloned SAM3 repository with Mac compatibility patches
   - `sam3/model_builder.py` - Model loading utilities
   - `sam3/model/sam3_image_processor.py` - `Sam3Processor` class (primary API)
   - `sam3/model/sam3_image.py` - Core SAM3 image model
   - `sam3/model/geometry_encoders.py` - **PATCHED** (see below)

3. **SAM3_REFERENCE.md** - Comprehensive SAM3 documentation
   - Complete API reference
   - Mac compatibility details
   - Advanced usage patterns

4. **EXPANSION_ROADMAP.md** - General feature ideas and research

5. **IMPLEMENTATION_PLAN.md** - **Active development plan** (6 tiers)
   - Concrete implementation steps with API examples
   - Mac/M4 compatibility research and patches
   - Video tracking patches (achievable with runtime monkey-patching)
   - Progress tracking checklist

### SAM3 Integration

The application uses SAM3's high-level processor API:

```python
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# Initialization
model = build_sam3_image_model(device="cpu", load_from_HF=True)
processor = Sam3Processor(model, device="cpu")

# Usage
state = processor.set_image(pil_image)
output = processor.set_text_prompt(state=state, prompt="person")

# Output structure
output["masks"]   # [N, 1, H, W] boolean tensors
output["boxes"]   # [N, 4] bounding boxes (x1,y1,x2,y2)
output["scores"]  # [N] confidence scores (0-1)
```

## Critical Mac Compatibility Patches

### 1. Triton Library Mock (webcam_app.py:8-44)

SAM3 imports Triton (CUDA-only library). Mock system implemented using `LazyMock` class that:
- Creates placeholder modules for `triton`, `triton.language`, `triton.backends`
- Implements decorators (`@triton.jit`, `@triton.autotune`) as pass-through
- Must be imported BEFORE any SAM3 imports

### 2. grid_sample Empty Tensor Patch (webcam_app.py:47-72)

MPS backend crashes on `torch.nn.functional.grid_sample` with empty tensors. Patch:
- Detects empty input/grid tensors (`numel() == 0`)
- Returns correctly-shaped zero tensor
- Falls back to CPU for problematic MPS shapes

**DO NOT REMOVE**: Required for application stability on Mac.

### 3. geometry_encoders.py Pin Memory Removal (sam3/sam3/model/geometry_encoders.py:658)

**Original code:**
```python
scale = scale.pin_memory().to(device=boxes_xyxy.device, non_blocking=True)
```

**Patched code:**
```python
scale = torch.tensor([W, H, W, H], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
```

**Reason**: `pin_memory()` causes device mismatch errors on Mac. Direct tensor creation avoids pinned memory allocation.

## Device Compatibility

**Current**: CPU-only (`DEVICE = "cpu"` in webcam_app.py:84)

**MPS (Apple Silicon GPU) Status**: Achievable with patches
- Image model: Works on CPU, MPS possible with additional patches
- Video model: Requires runtime monkey-patches (documented in `IMPLEMENTATION_PLAN.md`)
- SAM2 already has MPS support merged (PRs #192, #495, #567) - same patterns apply

**Key insight**: PyTorch 2.9.1 supports `torch.autocast` on MPS. The CUDA-specific code can be patched at runtime.

See `IMPLEMENTATION_PLAN.md` for complete video model patching instructions.

## Model Weights

- **Source**: Hugging Face Hub (`facebook/sam3`)
- **Size**: ~3.5GB
- **Auth**: Gated model - requires HF account + license acceptance
- **Storage**: Downloaded to `checkpoints/` on first run
- **Script**: `download_weights.py` for manual download

```bash
# Setup HF auth (one-time)
huggingface-cli login

# Manual download (optional)
python download_weights.py
```

## Dependencies

See `requirements.txt` for full list. Key dependencies:
- `torch==2.9.1` (torchvision, torchaudio)
- `gradio==6.2.0` (UI framework)
- `huggingface_hub==1.2.3` (model downloading)
- `pillow==12.0.0`, `numpy==1.26.4` (image processing)
- `opencv-python==4.9.0.80` (cv2)

**Note**: No explicit SAM3 pip package. Uses cloned repository in `sam3/` directory.

## Known Limitations

1. **Performance**:
   - ~4s for image encoding
   - ~0.6s for inference per prompt
   - CPU-bound (no GPU acceleration)

2. **Visualization**:
   - Single green overlay for all masks
   - No per-object distinction
   - No bounding box display

3. **Prompting**:
   - Single text prompt only
   - No geometric prompts (points/boxes)
   - No multi-prompt batching

## Development Workflow

### Testing Changes

```bash
# Activate environment
source .venv/bin/activate

# Run application
python webcam_app.py

# Test in browser at http://localhost:7861
```

### Adding New Features

1. Read `SAM3_REFERENCE.md` for SAM3 API capabilities
2. Check `EXPANSION_ROADMAP.md` for planned features
3. Maintain Mac compatibility patches when modifying imports
4. Test with both Upload and Webcam tabs

### Debugging

- Check console output for model loading progress
- Gradio error messages appear in Status textbox
- Full tracebacks printed to console (webcam_app.py:138)

## Important Files Not to Modify

- `sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz` - Tokenizer vocabulary (required for text prompts)
- `checkpoints/` contents - Downloaded model weights
- `.venv/` - Python virtual environment

## Future Enhancement Ideas

See `IMPLEMENTATION_PLAN.md` for the **active 6-tier development plan**:

| Tier | Feature | Status |
|------|---------|--------|
| 1 | Confidence slider, bounding boxes, colors | Pending |
| 2 | Multi-prompt segmentation | Pending |
| 3 | Interactive box prompts | Pending |
| 4 | Batch processing & export | Pending |
| 5 | Video tracking (with Mac patches) | Pending |
| 6 | Agent Mode (LLM integration) | Pending |

**All 6 tiers are achievable on M4 Mac.**

See `EXPANSION_ROADMAP.md` for additional ideas beyond the current plan.
