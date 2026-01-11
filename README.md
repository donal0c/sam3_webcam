# SAM3 Webcam App

A Gradio-based application for text-driven image segmentation using Meta's **SAM3 (Segment Anything Model 3)** foundation model.

**Features:**
- Text-based image segmentation ("find person", "segment car", etc.)
- Webcam and image upload support
- Multi-prompt segmentation with color-coded results
- Interactive box prompts for refinement
- Batch processing with export
- Video tracking support

**Status:** Working on Mac (Apple Silicon) with CPU. MPS acceleration achievable with included patches.

## Demo

Upload an image or use your webcam, enter a text prompt like "person" or "car", and get instant segmentation masks.

## Quick Start

### Prerequisites

- Python 3.10+
- ~4GB disk space for model weights
- Hugging Face account with access to [facebook/sam3](https://huggingface.co/facebook/sam3) (gated model)

### Installation

```bash
# Clone the repository
git clone https://github.com/donal0c/sam3_webcam.git
cd sam3_webcam

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Authenticate with Hugging Face (required for model download)
huggingface-cli login
```

### Running the App

```bash
source .venv/bin/activate
python webcam_app.py
```

Open http://localhost:7861 in your browser.

## Architecture

```
sam3_webcam/
├── webcam_app.py          # Main Gradio application
├── sam3/                  # SAM3 model (cloned with Mac patches)
├── checkpoints/           # Model weights (downloaded on first run)
├── requirements.txt       # Python dependencies
└── docs/
    ├── IMPLEMENTATION_PLAN.md
    └── SAM3_REFERENCE.md
```

### SAM3 Integration

The app uses SAM3's high-level processor API:

```python
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# Initialize
model = build_sam3_image_model(device="cpu", load_from_HF=True)
processor = Sam3Processor(model, device="cpu")

# Segment
state = processor.set_image(pil_image)
output = processor.set_text_prompt(state=state, prompt="person")

# Results
masks = output["masks"]   # [N, 1, H, W] boolean tensors
boxes = output["boxes"]   # [N, 4] bounding boxes
scores = output["scores"] # [N] confidence scores
```

## Mac Compatibility

This project includes patches for running SAM3 on Apple Silicon (M1/M2/M3/M4):

1. **Triton Library Mock** - SAM3 imports Triton (CUDA-only), which is mocked for Mac
2. **grid_sample Patch** - Handles empty tensor edge cases on MPS backend
3. **Pin Memory Removal** - Avoids CUDA-specific memory operations

See `CLAUDE.md` for detailed patch documentation.

## Features

| Feature | Status |
|---------|--------|
| Text-based segmentation | Done |
| Confidence threshold control | Done |
| Bounding box visualization | Done |
| Multi-prompt segmentation | Done |
| Interactive box prompts | Done |
| Batch processing | Done |
| Video tracking | Done |
| Agent Mode (LLM integration) | Planned |

## Performance

On Apple Silicon (CPU mode):
- Image encoding: ~4 seconds
- Inference per prompt: ~0.6 seconds

## Model Weights

Model weights are downloaded automatically from Hugging Face on first run. Manual download:

```bash
python download_weights.py
```

**Note:** SAM3 is a gated model. You must:
1. Create a [Hugging Face account](https://huggingface.co/join)
2. Accept the license at [facebook/sam3](https://huggingface.co/facebook/sam3)
3. Create an [access token](https://huggingface.co/settings/tokens)

## Development

```bash
# Activate environment
source .venv/bin/activate

# Run with auto-reload
python webcam_app.py

# Test at http://localhost:7861
```

## License

This project wraps Meta's SAM3 model. See the [SAM3 license](https://huggingface.co/facebook/sam3) for model usage terms.

## Acknowledgments

- [Meta AI Research](https://ai.meta.com/) - SAM3 model
- [Gradio](https://gradio.app/) - UI framework
- [Hugging Face](https://huggingface.co/) - Model hosting
