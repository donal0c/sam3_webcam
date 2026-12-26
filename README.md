# SAM3 Webcam

Upload a street scene and type **bicycle** to see which pixels belong to the bikes. Add a second prompt to mark another object in a different colour, or draw a box to refine the selection.

I built a Gradio interface around [Meta’s SAM3](https://huggingface.co/facebook/sam3) for webcam images, uploads, batches and video. The engineering challenge was getting the model running on Apple Silicon. The app handles CUDA-specific operations and runs image and video inference on the Mac CPU.

## Try it

After setup, open **Upload Image** or **Webcam**. Start with a single object name, then adjust the confidence threshold and turn on bounding boxes to inspect the matches. **Batch Processing** exports results for multiple images. **Video Processing** tracks objects across frames.

## Quick Start

### Prerequisites

- Python 3.12 recommended for the pinned dependencies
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
hf auth login
```

### Running the App

```bash
source .venv/bin/activate
python webcam_app.py
```

Open [localhost:7861](http://localhost:7861) in your browser. The current launcher listens on all network interfaces. Run it on a trusted network.

## Mac compatibility

[The application](webcam_app.py) sets up the compatibility layer before importing SAM3. It handles CUDA-specific tensor creation, avoids pinned memory on CPU and works around Triton imports. The code also includes a fallback for an empty-tensor case in `grid_sample`. The app uses CPU inference on Mac even when MPS is available.

The original Apple Silicon CPU measurements were about four seconds to encode an image and 0.6 seconds per prompt. These are separate stages, so trying a second prompt on the same image can be much quicker than loading a new image.

See [the implementation plan](IMPLEMENTATION_PLAN.md), [SAM3 notes](SAM3_REFERENCE.md) and [compatibility notes](CLAUDE.md) for additional background.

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

## Model Weights

Model weights are downloaded automatically from Hugging Face on first run. Manual download:

```bash
python download_weights.py
```

**Note:** SAM3 is a gated model. You must:
1. Create a [Hugging Face account](https://huggingface.co/join)
2. Accept the license at [facebook/sam3](https://huggingface.co/facebook/sam3)
3. Create an [access token](https://huggingface.co/settings/tokens)

## License

This project wraps Meta's SAM3 model. See the [SAM3 license](https://huggingface.co/facebook/sam3) for model usage terms.

## Acknowledgments

- [Meta AI Research](https://ai.meta.com/) - SAM3 model
- [Gradio](https://gradio.app/) - UI framework
- [Hugging Face](https://huggingface.co/) - Model hosting
