# SAM3 Webcam App: Expansion Roadmap

> **Document Purpose**: Comprehensive guide to expanding the SAM3 webcam application with advanced capabilities
> **Created**: December 31, 2024
> **Status**: Research complete, ready for implementation

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Current State Analysis](#current-state-analysis)
3. [SAM3 Capabilities Overview](#sam3-capabilities-overview)
4. [Expansion Tiers](#expansion-tiers)
   - [Tier 1: Quick Wins](#tier-1-quick-wins)
   - [Tier 2: Video Capabilities](#tier-2-video-capabilities)
   - [Tier 3: Agent Mode](#tier-3-agent-mode)
   - [Tier 4: Domain-Specific](#tier-4-domain-specific)
   - [Tier 5: Creative Tools](#tier-5-creative-tools)
   - [Tier 6: Moonshots](#tier-6-moonshots)
5. [Implementation Priority](#implementation-priority)
6. [Technical Deep Dives](#technical-deep-dives)
7. [Research Findings](#research-findings)
8. [Resources](#resources)

---

## Executive Summary

SAM3 (Segment Anything Model 3) is Meta's latest foundation model released November 2024. It's **dramatically more capable** than basic "text prompt → mask" functionality. Key differentiators from SAM2:

- **270K open vocabulary concepts** (vs. SAM2's visual-only prompts)
- **Text + visual + geometric prompts** combined
- **Presence token** for discriminating similar concepts ("red car" vs "blue car")
- **Video tracking** with memory mechanism
- **Agent mode** with MLLM integration for complex queries
- **848M parameters** delivering 75-80% of human performance

Current app utilizes ~5% of SAM3's capabilities. This roadmap expands to full potential.

---

## Current State Analysis

### What Works
- ✅ Text-based segmentation with single prompt
- ✅ Webcam + Upload image modes
- ✅ CPU-only operation (Mac compatible)
- ✅ Gradio UI with basic visualization
- ✅ Green mask overlay on detected objects

### What's Missing
- ❌ Multiple simultaneous prompts
- ❌ Confidence threshold control
- ❌ Video tracking capabilities
- ❌ Negative/exclusion prompts
- ❌ Visual exemplar prompts
- ❌ Agent mode for complex queries
- ❌ Interactive refinement
- ❌ Export functionality
- ❌ Video effects pipeline
- ❌ Batch processing

### Performance Baseline
- Image encoding: ~4s (CPU)
- Text inference: ~0.6s
- Total: ~4.6s per query
- Model size: 3.5GB
- Memory: ~6-8GB recommended

---

## SAM3 Capabilities Overview

### Core Architecture

```
┌─────────────────────────────────────────────────────┐
│                 SAM3 Foundation Model               │
├─────────────────────────────────────────────────────┤
│  Vision Encoder (ViT)                               │
│    ↓                                                 │
│  Image Embeddings (reusable for multiple prompts)   │
│    ↓                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │ Text Encoder │  │ Geometry     │  │ Visual    │ │
│  │ (270K vocab) │  │ Encoder      │  │ Exemplars │ │
│  └──────────────┘  └──────────────┘  └───────────┘ │
│          ↓                ↓                ↓         │
│  ┌──────────────────────────────────────────────┐   │
│  │  DETR Decoder with Presence Token           │   │
│  └──────────────────────────────────────────────┘   │
│          ↓                                           │
│  Masks + Boxes + Scores + Confidence                │
└─────────────────────────────────────────────────────┘
```

### Key Innovations

1. **Presence Token**: Distinguishes similar concepts
   - "player in white" vs "player in red"
   - "oven handle" vs "door handle"
   - Reduces false positives by 40%

2. **Open Vocabulary**: 270K concepts without training
   - Trained on 4M unique concepts
   - SA-CO benchmark: 54.1 cgF1 vs 24.6 for OWLv2
   - Achieves 75% of human performance

3. **Multi-Modal Prompting**: Combine text + geometry + visual
   - Text: "person"
   - + Negative box: exclude specific region
   - + Visual exemplar: "find similar objects"

4. **Video Memory**: Tracks objects across frames
   - Streaming memory bank (7 frames)
   - Handles occlusions and scene changes
   - Interactive correction during propagation

---

## Expansion Tiers

### TIER 1: Quick Wins

Enhance current functionality with minimal code changes.

#### 1.1 Multi-Object Segmentation

**Capability**: Segment multiple object types simultaneously.

**Current Limitation**: One prompt at a time, re-encodes image each time.

**Enhancement**: Reuse image encoding for multiple prompts.

```python
def segment_multi_prompt(image, prompts, threshold=0.5):
    """
    Segment multiple object types in one image.

    Args:
        image: PIL Image
        prompts: List of text prompts ["person", "car", "dog"]
        threshold: Confidence threshold

    Returns:
        Dict mapping prompt to outputs
    """
    processor.confidence_threshold = threshold
    state = processor.set_image(image)  # Encode once

    results = {}
    for prompt in prompts:
        output = processor.set_text_prompt(state=state, prompt=prompt)
        results[prompt] = {
            "masks": output["masks"],
            "boxes": output["boxes"],
            "scores": output["scores"],
            "count": len(output["scores"])
        }
        processor.reset_all_prompts(state)  # Keep image encoding

    return results
```

**UI Changes**:
```python
# Gradio interface enhancement
with gr.Row():
    prompts_input = gr.Textbox(
        label="Prompts (comma-separated)",
        value="person, car, backpack",
        placeholder="Enter multiple prompts separated by commas"
    )

# Color-coded visualization
def visualize_multi_results(image, results):
    colors = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Cyan
    ]

    overlay = image.convert("RGBA")
    legend_items = []

    for idx, (prompt, output) in enumerate(results.items()):
        color = colors[idx % len(colors)]
        masks = output["masks"]

        for mask in masks:
            mask_2d = mask.squeeze().cpu().numpy()
            if np.any(mask_2d):
                mask_uint8 = (mask_2d > 0.5).astype(np.uint8) * 255
                color_layer = Image.new("RGBA", overlay.size, (*color, 100))
                overlay.paste(color_layer, (0, 0), Image.fromarray(mask_uint8, "L"))

        legend_items.append(f"{prompt}: {output['count']} detected")

    return overlay.convert("RGB"), "\n".join(legend_items)
```

**Performance**:
- First prompt: 4.6s (encoding + inference)
- Each additional: 0.6s (inference only)
- 5 prompts: ~7s total vs 23s individually

---

#### 1.2 Confidence Threshold Slider

**Capability**: Dynamically adjust detection sensitivity without re-running inference.

**Implementation**:
```python
def update_confidence(threshold, state):
    """
    Update confidence threshold and re-filter results.
    Extremely fast as it only re-filters existing predictions.

    Args:
        threshold: Float between 0.0 and 1.0
        state: Inference state with cached results

    Returns:
        Updated state with filtered results
    """
    processor.confidence_threshold = threshold
    if state is not None and "boxes" in state:
        state = processor.set_confidence_threshold(threshold, state)
    return state
```

**UI Addition**:
```python
with gr.Row():
    confidence_slider = gr.Slider(
        minimum=0.1,
        maximum=0.9,
        value=0.5,
        step=0.05,
        label="Confidence Threshold",
        info="Lower = more detections (may include false positives)"
    )

# Real-time update on slider change
confidence_slider.change(
    fn=update_confidence,
    inputs=[confidence_slider, state],
    outputs=[output_image, status_text]
)
```

**Use Cases**:
- Lower threshold (0.3): Find all possible matches, tolerate false positives
- Medium threshold (0.5): Balanced default
- High threshold (0.7): Only high-confidence detections

---

#### 1.3 Negative Box Prompts

**Capability**: Exclude specific regions from segmentation.

**Use Case**: "Find all handles EXCEPT the oven handle"

**Implementation**:
```python
def add_exclusion_box(state, box_coords, normalized=False):
    """
    Add a negative (exclusion) box to the segmentation.

    Args:
        state: Inference state
        box_coords: [x, y, w, h] or [cx, cy, w, h] depending on format
        normalized: If True, coords are in [0, 1] range

    Returns:
        Updated state with exclusion applied
    """
    if not normalized:
        # Convert to normalized [cx, cy, w, h]
        img_w = state["original_width"]
        img_h = state["original_height"]

        x, y, w, h = box_coords
        cx = (x + w/2) / img_w
        cy = (y + h/2) / img_h
        w_norm = w / img_w
        h_norm = h / img_h
        box_coords = [cx, cy, w_norm, h_norm]

    # Add negative box (label=False means exclude)
    state = processor.add_geometric_prompt(
        box=box_coords,
        label=False,  # NEGATIVE/EXCLUSION
        state=state
    )

    return state
```

**Workflow**:
```python
# Step 1: Text prompt
state = processor.set_image(image)
state = processor.set_text_prompt(state=state, prompt="handle")

# Step 2: Add exclusion boxes
exclusion_boxes = [
    [0.2, 0.4, 0.15, 0.1],  # Oven handle region
    [0.7, 0.3, 0.1, 0.08],  # Another exclusion
]

for box in exclusion_boxes:
    state = add_exclusion_box(state, box, normalized=True)

# Result: All handles except those in exclusion zones
```

**UI Addition**:
```python
# Drawing mode for exclusion boxes
with gr.Row():
    draw_mode = gr.Radio(
        choices=["View", "Draw Exclusion Box"],
        value="View",
        label="Mode"
    )

# Use gr.ImageEditor for drawing rectangles
image_editor = gr.ImageEditor(
    label="Image (draw red boxes to exclude regions)",
    brush=gr.Brush(colors=["#ff0000"]),  # Red for exclusions
    sources=["webcam", "upload"]
)
```

---

#### 1.4 Visual Exemplar Prompts

**Capability**: "Find objects similar to this box" without text.

**Use Case**: Draw a box around one shoe → find ALL shoes.

**Implementation**:
```python
def segment_by_visual_exemplar(image, exemplar_box):
    """
    Segment all objects visually similar to the exemplar.

    Args:
        image: PIL Image
        exemplar_box: [x, y, w, h] bounding box of example object

    Returns:
        All visually similar objects
    """
    state = processor.set_image(image)

    # Normalize box coordinates
    img_w, img_h = image.size
    x, y, w, h = exemplar_box
    cx = (x + w/2) / img_w
    cy = (y + h/2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h

    # Use "visual" as text prompt (tells model to rely on box only)
    state = processor.add_geometric_prompt(
        box=[cx, cy, w_norm, h_norm],
        label=True,
        state=state
    )

    return state
```

**Advanced: Multi-Exemplar**:
```python
def segment_by_multi_exemplar(image, exemplar_boxes):
    """
    Use multiple exemplar boxes to refine what you're looking for.

    Args:
        exemplar_boxes: List of positive example boxes

    Returns:
        Objects matching ALL exemplars
    """
    state = processor.set_image(image)

    for box in exemplar_boxes:
        state = add_positive_box(state, box)

    return state
```

**UI Pattern**:
```python
# Step 1: User draws box around example object
# Step 2: Click "Find Similar"
# Step 3: SAM3 finds all visually similar objects

with gr.Row():
    gr.Markdown("""
    ### Visual Exemplar Mode
    1. Draw a box around an example object
    2. Click "Find Similar Objects"
    3. SAM3 will find all visually similar items
    """)
```

---

#### 1.5 Batch Processing Mode

**Capability**: Process multiple images with same prompts.

**Implementation**:
```python
def batch_segment(image_paths, prompts, output_dir, threshold=0.5):
    """
    Process multiple images in batch mode.

    Args:
        image_paths: List of image file paths
        prompts: List of text prompts to apply to all images
        output_dir: Directory to save results
        threshold: Confidence threshold

    Returns:
        Summary statistics
    """
    processor.confidence_threshold = threshold
    results_summary = []

    for img_path in tqdm(image_paths, desc="Processing images"):
        image = Image.open(img_path).convert("RGB")
        state = processor.set_image(image)

        img_results = {}
        for prompt in prompts:
            output = processor.set_text_prompt(state=state, prompt=prompt)
            img_results[prompt] = len(output["scores"])
            processor.reset_all_prompts(state)

        # Save annotated image
        annotated = visualize_results(image, img_results)
        output_path = os.path.join(output_dir, os.path.basename(img_path))
        annotated.save(output_path)

        results_summary.append({
            "image": os.path.basename(img_path),
            **img_results
        })

    # Save CSV summary
    import pandas as pd
    df = pd.DataFrame(results_summary)
    df.to_csv(os.path.join(output_dir, "batch_results.csv"), index=False)

    return df
```

**UI Addition**:
```python
with gr.Tab("Batch Processing"):
    gr.Markdown("### Process Multiple Images")

    with gr.Row():
        batch_files = gr.Files(label="Upload Images", file_count="multiple")
        batch_prompts = gr.Textbox(label="Prompts (comma-separated)")

    batch_btn = gr.Button("Process Batch", variant="primary")
    batch_results = gr.Dataframe(label="Results Summary")

    batch_btn.click(
        fn=batch_segment,
        inputs=[batch_files, batch_prompts],
        outputs=[batch_results]
    )
```

---

### TIER 2: Video Capabilities

Major feature expansion to video segmentation and tracking.

#### 2.1 Real-Time Video Object Tracking

**Capability**: Click once on an object in video → track it through entire video.

**Key Features**:
- Streaming memory mechanism (7 frames)
- Handles occlusions and scene changes
- Interactive correction during propagation
- Bidirectional tracking (forward AND backward)
- Multiple object tracking simultaneously

**Architecture**:
```python
from sam3.model_builder import build_sam3_video_predictor

class VideoSegmentationApp:
    def __init__(self):
        self.video_predictor = build_sam3_video_predictor(
            checkpoint_path=None,  # Auto-download from HF
            bpe_path="sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
            apply_temporal_disambiguation=True
        )
        self.active_sessions = {}

    def start_tracking_session(self, video_path):
        """
        Initialize a video tracking session.

        Returns:
            session_id for subsequent operations
        """
        response = self.video_predictor.handle_request({
            "type": "start_session",
            "resource_path": video_path,
        })

        session_id = response["session_id"]
        self.active_sessions[session_id] = {
            "video_path": video_path,
            "objects": {},
            "current_frame": 0
        }

        return session_id

    def add_text_prompt(self, session_id, frame_idx, text_prompt, obj_id=None):
        """
        Add a text prompt on a specific frame.

        Args:
            session_id: Session identifier
            frame_idx: Frame index to add prompt (usually 0)
            text_prompt: Text description of object
            obj_id: Optional object ID (auto-assigned if None)
        """
        response = self.video_predictor.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": frame_idx,
            "text": text_prompt,
            "obj_id": obj_id
        })

        return response

    def add_point_prompt(self, session_id, frame_idx, point, label=1, obj_id=None):
        """
        Add a click/point prompt on a specific frame.

        Args:
            point: [x, y] coordinates
            label: 1 for foreground, 0 for background
        """
        response = self.video_predictor.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": frame_idx,
            "points": [point],
            "point_labels": [label],
            "obj_id": obj_id
        })

        return response

    def propagate_through_video(self, session_id, direction="both"):
        """
        Propagate segmentation through video.

        Args:
            direction: "forward", "backward", or "both"

        Yields:
            Frame-by-frame results
        """
        for result in self.video_predictor.handle_stream_request({
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": direction
        }):
            yield result

    def remove_object(self, session_id, obj_id):
        """Remove a tracked object from the session."""
        return self.video_predictor.handle_request({
            "type": "remove_object",
            "session_id": session_id,
            "obj_id": obj_id
        })

    def reset_session(self, session_id):
        """Clear all prompts and objects in session."""
        return self.video_predictor.handle_request({
            "type": "reset_session",
            "session_id": session_id
        })
```

**Example Workflow**:
```python
# Initialize video tracking
app = VideoSegmentationApp()
session_id = app.start_tracking_session("input_video.mp4")

# User clicks on person at frame 0
app.add_point_prompt(
    session_id=session_id,
    frame_idx=0,
    point=[400, 300],  # Click coordinates
    label=1,  # Foreground
    obj_id=1
)

# User types "person in red shirt" for refinement
app.add_text_prompt(
    session_id=session_id,
    frame_idx=0,
    text_prompt="person in red shirt",
    obj_id=1
)

# Propagate through entire video
for frame_result in app.propagate_through_video(session_id):
    frame_idx = frame_result["frame_idx"]
    masks = frame_result["masks"]  # Dict of obj_id -> mask

    # Visualize masks on frame
    frame = get_video_frame(frame_idx)
    annotated = overlay_masks(frame, masks)
    display(annotated)
```

**Interactive Correction**:
```python
# If tracking fails at frame 50, add correction
app.add_point_prompt(
    session_id=session_id,
    frame_idx=50,
    point=[420, 310],  # Corrected position
    label=1,
    obj_id=1
)

# Re-propagate from correction point forward
for result in app.propagate_through_video(session_id, direction="forward"):
    # Updated tracking from frame 50 onwards
    pass
```

---

#### 2.2 Live Webcam Video Effects

**Capability**: Real-time video effects using segmentation.

**24 Effect Categories** (from SAM2 demo):

| Category | Effects |
|----------|---------|
| **Background** | Blur, Replace, Desaturate, Pixelate, Gradient |
| **Foreground** | Highlight, Glow, Outline, Shadow, Zoom |
| **Object** | Cutout, Erase, Duplicate, Mirror |
| **Creative** | Cartoon, Sketch, Oil Paint, Watercolor |
| **Utility** | Privacy Blur, Green Screen, Depth Fade |

**Implementation Example: Background Blur**:
```python
import cv2
import numpy as np

def apply_background_blur(frame, mask, blur_strength=21):
    """
    Blur background while keeping foreground sharp.

    Args:
        frame: Input frame (numpy array)
        mask: Binary mask (True = foreground)
        blur_strength: Blur kernel size (odd number)

    Returns:
        Processed frame
    """
    # Ensure blur_strength is odd
    blur_strength = blur_strength if blur_strength % 2 == 1 else blur_strength + 1

    # Blur entire frame
    blurred = cv2.GaussianBlur(frame, (blur_strength, blur_strength), 0)

    # Composite: sharp foreground + blurred background
    mask_3ch = np.stack([mask, mask, mask], axis=-1)
    result = np.where(mask_3ch, frame, blurred)

    return result.astype(np.uint8)
```

**Background Replacement**:
```python
def replace_background(frame, mask, background_image=None, background_color=None):
    """
    Replace background with image or solid color.

    Args:
        background_image: PIL Image or numpy array
        background_color: RGB tuple (0-255) if no image
    """
    if background_image is not None:
        # Resize background to match frame
        bg = cv2.resize(background_image, (frame.shape[1], frame.shape[0]))
    elif background_color is not None:
        # Solid color background
        bg = np.full_like(frame, background_color)
    else:
        raise ValueError("Must provide either background_image or background_color")

    # Composite foreground onto background
    mask_3ch = np.stack([mask, mask, mask], axis=-1)
    result = np.where(mask_3ch, frame, bg)

    return result.astype(np.uint8)
```

**Selective Desaturation**:
```python
def selective_desaturation(frame, mask, saturation_factor=0.0):
    """
    Desaturate background, keep foreground colored.

    Args:
        saturation_factor: 0.0 = full grayscale, 1.0 = full color
    """
    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)

    # Reduce saturation of background
    hsv[:, :, 1] = np.where(mask, hsv[:, :, 1], hsv[:, :, 1] * saturation_factor)

    # Convert back to RGB
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return result
```

**Real-Time Pipeline**:
```python
class RealtimeEffectsApp:
    def __init__(self):
        self.video_predictor = build_sam3_video_predictor()
        self.current_effect = "blur"
        self.effect_params = {"blur_strength": 21}

    def process_webcam_stream(self):
        """
        Real-time webcam processing with effects.
        """
        cap = cv2.VideoCapture(0)
        session_id = None
        frame_idx = 0

        # User selects object on first frame
        ret, first_frame = cap.read()
        click_point = get_user_click(first_frame)  # Wait for user to click

        # Initialize tracking session
        session_id = self.start_session_from_frame(first_frame)
        self.add_point_prompt(session_id, 0, click_point, obj_id=1)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Get mask for current frame
            mask = self.get_frame_mask(session_id, frame_idx, obj_id=1)

            # Apply selected effect
            if self.current_effect == "blur":
                output = apply_background_blur(frame, mask, **self.effect_params)
            elif self.current_effect == "replace":
                output = replace_background(frame, mask, **self.effect_params)
            elif self.current_effect == "desaturate":
                output = selective_desaturation(frame, mask, **self.effect_params)
            else:
                output = frame

            # Display
            cv2.imshow("SAM3 Effects", output)

            frame_idx += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
```

**Gradio UI for Effects**:
```python
with gr.Tab("Video Effects"):
    gr.Markdown("### Real-Time Video Effects")

    with gr.Row():
        video_input = gr.Video(label="Upload Video")
        effect_dropdown = gr.Dropdown(
            choices=[
                "Background Blur",
                "Background Replace",
                "Selective Desaturation",
                "Foreground Cutout",
                "Edge Glow",
                "Pixelate Background"
            ],
            value="Background Blur",
            label="Effect"
        )

    with gr.Row():
        effect_strength = gr.Slider(
            minimum=1,
            maximum=50,
            value=21,
            step=2,
            label="Effect Strength"
        )
        background_image = gr.Image(
            label="Background (for Replace effect)",
            type="pil"
        )

    process_btn = gr.Button("Process Video", variant="primary")
    video_output = gr.Video(label="Result")
```

---

### TIER 3: Agent Mode

Revolutionary capability for complex query understanding.

#### 3.1 SAM3 Agent Overview

**What It Does**: Uses an MLLM (Multi-Modal Large Language Model) to decompose complex text queries into actionable segmentation steps.

**Example Queries**:
- "the leftmost child wearing blue vest"
- "the person holding a coffee cup"
- "the red car in the background, not the one in front"
- "all faces except the one with sunglasses"
- "the dog sitting, not the one standing"

**Architecture**:
```
User Query: "the leftmost child wearing blue vest"
     ↓
┌─────────────────────────────────────────────┐
│  MLLM (Qwen3-VL-8B)                         │
│  - Understands spatial relationships        │
│  - Decomposes complex queries               │
│  - Examines visual evidence                 │
└─────────────────────────────────────────────┘
     ↓
Tool Selection: segment_phrase("child")
     ↓
┌─────────────────────────────────────────────┐
│  SAM3                                       │
│  - Segments all children                    │
│  - Returns N candidate masks                │
└─────────────────────────────────────────────┘
     ↓
Mask Evaluation Loop:
  For each mask:
    - MLLM examines mask + zoomed region
    - Checks: "Is this wearing blue vest?"
    - Verdict: Accept or Reject
     ↓
Spatial Filtering:
  - MLLM: "Which accepted mask is leftmost?"
  - Returns: Final precise mask
```

---

#### 3.2 Agent Implementation

**Prerequisites**:
- MLLM server (Qwen3-VL-8B recommended)
- vLLM for efficient inference
- ~24GB VRAM for MLLM (can run on separate machine)

**Setup MLLM Server**:
```bash
# In separate conda environment
conda create -n vllm python=3.12
conda activate vllm
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu128

# Start server
vllm serve Qwen/Qwen3-VL-8B-Thinking \
    --tensor-parallel-size 4 \
    --allowed-local-media-path / \
    --enforce-eager \
    --port 8001
```

**Agent Core**:
```python
from sam3.agent.client_llm import send_generate_request
from sam3.agent.client_sam3 import call_sam_service
from sam3.agent.inference import run_single_image_inference
from functools import partial

class SAM3Agent:
    def __init__(self, sam3_processor, llm_server_url, llm_model):
        self.sam3_processor = sam3_processor
        self.llm_server_url = llm_server_url
        self.llm_model = llm_model

        # Configure LLM client
        self.llm_config = {
            "provider": "vllm",
            "model": llm_model,
            "api_key": "DUMMY_API_KEY",  # vLLM doesn't need real key
            "name": "qwen3_vl_8b"
        }

        # Partial functions for agent
        self.send_request = partial(
            send_generate_request,
            server_url=llm_server_url,
            model=llm_model,
            api_key=self.llm_config["api_key"]
        )

        self.call_sam = partial(
            call_sam_service,
            sam3_processor=sam3_processor
        )

    def segment_complex_query(self, image_path, query, debug=False):
        """
        Segment objects using complex natural language query.

        Args:
            image_path: Path to image
            query: Complex query like "the leftmost child wearing blue vest"
            debug: If True, saves debug messages

        Returns:
            (messages, final_outputs, rendered_image)
        """
        output_image_path = run_single_image_inference(
            image_path,
            query,
            self.llm_config,
            self.send_request,
            self.call_sam,
            debug=debug,
            output_dir="agent_output"
        )

        return output_image_path
```

**Agent Tools** (what MLLM can call):

1. **segment_phrase**: Segment objects by simple noun phrase
```json
{
  "name": "segment_phrase",
  "parameters": {
    "text_prompt": "child"
  }
}
```

2. **examine_each_mask**: Iteratively check each mask with MLLM
```json
{
  "name": "examine_each_mask",
  "parameters": {}
}
```

3. **select_masks_and_return**: Return final selected masks
```json
{
  "name": "select_masks_and_return",
  "parameters": {
    "final_answer_masks": [1, 3]
  }
}
```

4. **report_no_mask**: Report no valid segmentation found
```json
{
  "name": "report_no_mask",
  "parameters": {}
}
```

---

#### 3.3 Agent Workflow Example

**Query**: "the leftmost child wearing blue vest"

**Step-by-Step Execution**:

```
Round 1:
  MLLM: Calls segment_phrase("child")
  SAM3: Returns 4 candidate masks
  Response: "Found 4 children, examining each..."

Round 2:
  MLLM: Calls examine_each_mask()
  For Mask 1:
    - Shows zoomed view to MLLM
    - MLLM: "Red vest, not blue" → Reject
  For Mask 2:
    - Shows zoomed view
    - MLLM: "Blue vest!" → Accept
  For Mask 3:
    - Shows zoomed view
    - MLLM: "Yellow shirt, not vest" → Reject
  For Mask 4:
    - Shows zoomed view
    - MLLM: "Blue vest!" → Accept
  Remaining: Masks 2 and 4

Round 3:
  MLLM: Analyzes spatial positions
  MLLM: "Mask 2 is leftmost"
  Calls select_masks_and_return([2])

Final Result: Precise mask of leftmost child with blue vest
```

**Advantages Over Simple Prompting**:
- Understands complex spatial relationships
- Can filter by attributes (color, pose, activity)
- Self-corrects by examining visual evidence
- Handles negative constraints ("not the one...")

---

#### 3.4 Agent UI Integration

```python
with gr.Tab("Agent Mode"):
    gr.Markdown("""
    ### 🧠 SAM3 Agent - Complex Query Understanding

    The agent can understand complex queries with:
    - Spatial relationships: "leftmost", "in the background", "between"
    - Attributes: "wearing blue", "holding coffee", "sitting down"
    - Negations: "not the red one", "except the person with glasses"

    **Examples**:
    - "the person on the left wearing sunglasses"
    - "all cars except the white one"
    - "the dog that is sitting, not standing"
    """)

    with gr.Row():
        agent_image = gr.Image(type="filepath", label="Upload Image")
        agent_query = gr.Textbox(
            label="Complex Query",
            placeholder="the leftmost child wearing blue vest",
            lines=3
        )

    with gr.Row():
        agent_debug = gr.Checkbox(label="Enable Debug Mode", value=False)
        agent_btn = gr.Button("Run Agent", variant="primary")

    agent_output = gr.Image(label="Result")
    agent_log = gr.Textbox(label="Agent Reasoning", lines=10)

    def run_agent_ui(image_path, query, debug):
        agent = SAM3Agent(
            sam3_processor=processor,
            llm_server_url="http://localhost:8001/v1",
            llm_model="Qwen/Qwen3-VL-8B-Thinking"
        )

        output_path = agent.segment_complex_query(image_path, query, debug)

        # Read debug log if available
        log = ""
        if debug and os.path.exists("agent_output/agent_debug_out"):
            log = read_debug_log()

        return output_path, log

    agent_btn.click(
        fn=run_agent_ui,
        inputs=[agent_image, agent_query, agent_debug],
        outputs=[agent_output, agent_log]
    )
```

**System Prompt** (simplified):
```
You are an AI assistant helping with visual segmentation. You have access to:

1. segment_phrase(text_prompt: str): Segment objects matching a simple noun phrase
2. examine_each_mask(): Examine each mask individually to filter by attributes
3. select_masks_and_return(final_answer_masks: List[int]): Return final masks
4. report_no_mask(): Report no valid segmentation found

Rules:
- Start with segment_phrase using a general noun phrase
- Use examine_each_mask to filter by attributes/spatial position
- Only select masks that precisely match the user's query
- Never invent masks that don't exist
- Always provide reasoning for your decisions
```

---

### TIER 4: Domain-Specific Applications

Optimizations for specific use cases.

#### 4.1 SAR (Search and Rescue) Mode

**Target Use Case**: Aerial/drone footage for emergency response.

**Key Features**:
- Thermal image preprocessing
- Person detection optimized for aerial views
- Equipment detection (backpacks, tents, vehicles)
- Alert system for positive detections
- GPS coordinate overlay

**Implementation**:
```python
class SARMode:
    """Search and Rescue specialized mode"""

    SAR_PROMPTS = [
        "person",
        "human body",
        "person lying down",
        "bright colored clothing",
        "backpack",
        "tent",
        "camping gear",
        "vehicle",
        "boat",
        "debris",
        "emergency equipment"
    ]

    def __init__(self, processor):
        self.processor = processor
        self.detections = []

    def preprocess_thermal(self, image, temperature_range=(20, 40)):
        """
        Preprocess thermal imagery for better detection.

        Args:
            image: Thermal image (single channel or false-color)
            temperature_range: Min and max temperature in Celsius

        Returns:
            Normalized RGB image
        """
        # Normalize temperature range
        if len(image.shape) == 2:  # Grayscale thermal
            normalized = np.clip(image, temperature_range[0], temperature_range[1])
            normalized = (normalized - temperature_range[0]) / (temperature_range[1] - temperature_range[0])
            normalized = (normalized * 255).astype(np.uint8)

            # Convert to RGB with false color (hot = red)
            colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
            image = Image.fromarray(colored)

        return image

    def preprocess_aerial(self, image, altitude_meters=None):
        """
        Preprocess aerial imagery based on altitude.

        Args:
            altitude_meters: Drone altitude (if known)

        Returns:
            Preprocessed image
        """
        # Adjust for altitude-based scale
        if altitude_meters is not None:
            # Higher altitude = more context needed
            if altitude_meters > 100:
                # Enhance contrast for distant objects
                image = ImageEnhance.Contrast(image).enhance(1.5)

            # Lower altitude = sharpen details
            if altitude_meters < 50:
                image = image.filter(ImageFilter.SHARPEN)

        # Histogram equalization for better visibility
        img_array = np.array(image)
        for i in range(3):  # RGB channels
            img_array[:,:,i] = cv2.equalizeHist(img_array[:,:,i])

        return Image.fromarray(img_array)

    def scan_image(self, image, thermal=False, altitude=None, threshold=0.4):
        """
        Scan image for SAR targets.

        Args:
            image: Input image (RGB or thermal)
            thermal: If True, apply thermal preprocessing
            altitude: Drone altitude in meters
            threshold: Lower threshold for SAR (catch more possibilities)

        Returns:
            Dictionary of detections
        """
        # Preprocess based on image type
        if thermal:
            image = self.preprocess_thermal(image)
        elif altitude is not None:
            image = self.preprocess_aerial(image, altitude)

        # Encode image once
        self.processor.confidence_threshold = threshold
        state = self.processor.set_image(image)

        # Scan for all SAR-relevant objects
        detections = {}
        for prompt in self.SAR_PROMPTS:
            output = self.processor.set_text_prompt(state=state, prompt=prompt)

            if len(output["scores"]) > 0:
                detections[prompt] = {
                    "count": len(output["scores"]),
                    "boxes": output["boxes"].cpu().numpy(),
                    "scores": output["scores"].cpu().numpy(),
                    "masks": output["masks"].cpu().numpy(),
                    "priority": self._get_priority(prompt)
                }

            self.processor.reset_all_prompts(state)

        return detections

    def _get_priority(self, prompt):
        """Assign priority level for alerts"""
        high_priority = ["person", "human body", "person lying down"]
        medium_priority = ["bright colored clothing", "backpack", "tent"]

        if prompt in high_priority:
            return "HIGH"
        elif prompt in medium_priority:
            return "MEDIUM"
        else:
            return "LOW"

    def generate_alert(self, detections, gps_coords=None):
        """
        Generate alert summary for SAR team.

        Args:
            detections: Detection results from scan_image
            gps_coords: Optional GPS coordinates of image center

        Returns:
            Alert message
        """
        alerts = []

        for prompt, data in detections.items():
            if data["priority"] == "HIGH":
                alerts.append(f"⚠️  HIGH PRIORITY: {data['count']} {prompt}(s) detected")
            elif data["priority"] == "MEDIUM":
                alerts.append(f"📍 MEDIUM: {data['count']} {prompt}(s) detected")

        if not alerts:
            return "✅ No priority targets detected in this area"

        message = "\n".join(alerts)

        if gps_coords:
            message += f"\n\n📍 Location: {gps_coords[0]:.6f}, {gps_coords[1]:.6f}"

        return message

    def export_detection_kml(self, detections, gps_coords, output_path):
        """
        Export detections as KML for mapping software.

        Args:
            detections: Detection results
            gps_coords: GPS coordinates [lat, lon, altitude]
            output_path: Path to save KML file
        """
        import simplekml

        kml = simplekml.Kml()

        for prompt, data in detections.items():
            folder = kml.newfolder(name=prompt.title())

            for i, (box, score) in enumerate(zip(data["boxes"], data["scores"])):
                # Create placemark for each detection
                pnt = folder.newpoint(
                    name=f"{prompt} #{i+1}",
                    coords=[(gps_coords[1], gps_coords[0])]  # lon, lat
                )
                pnt.description = f"Confidence: {score:.2f}"
                pnt.style.iconstyle.icon.href = self._get_icon_url(data["priority"])

        kml.save(output_path)
```

**UI for SAR Mode**:
```python
with gr.Tab("SAR Mode"):
    gr.Markdown("""
    ### 🚁 Search and Rescue Mode

    Optimized for aerial/drone footage in emergency situations.

    **Features**:
    - Lower detection threshold to catch all possibilities
    - Thermal image support
    - Priority-based alerts
    - GPS coordinate overlay
    - KML export for mapping software
    """)

    with gr.Row():
        sar_image = gr.Image(label="Drone/Aerial Image", type="pil")
        sar_thermal = gr.Checkbox(label="Thermal Image", value=False)

    with gr.Row():
        sar_altitude = gr.Number(label="Altitude (meters)", value=100)
        sar_gps_lat = gr.Number(label="GPS Latitude", precision=6)
        sar_gps_lon = gr.Number(label="GPS Longitude", precision=6)

    sar_scan_btn = gr.Button("Scan for Targets", variant="primary")

    with gr.Row():
        sar_output = gr.Image(label="Detection Results")
        sar_alert = gr.Textbox(label="Alert Summary", lines=10)

    sar_export_btn = gr.Button("Export KML for Mapping")
    sar_kml_file = gr.File(label="Download KML")
```

---

#### 4.2 Sports Analytics Mode

**Target Use Case**: Player tracking, team analysis, formation visualization.

**Key Features**:
- Team color discrimination (SAM3's presence token advantage)
- Player position heatmaps
- Ball trajectory tracking
- Formation overlay
- Statistics export

**Implementation**:
```python
class SportsAnalytics:
    """Sports analytics with team tracking"""

    def __init__(self, processor):
        self.processor = processor
        self.team_colors = {
            "team_a": "white",
            "team_b": "red",
            "officials": "referee"
        }

    def detect_players_by_team(self, image, team_a_color, team_b_color):
        """
        Detect and separate players by team colors.

        Args:
            team_a_color: Color description for team A
            team_b_color: Color description for team B

        Returns:
            Dictionary with team_a, team_b, officials, ball
        """
        state = self.processor.set_image(image)

        results = {}

        # Detect team A players
        results["team_a"] = self.processor.set_text_prompt(
            state=state,
            prompt=f"player in {team_a_color} jersey"
        )
        self.processor.reset_all_prompts(state)

        # Detect team B players
        results["team_b"] = self.processor.set_text_prompt(
            state=state,
            prompt=f"player in {team_b_color} jersey"
        )
        self.processor.reset_all_prompts(state)

        # Detect officials
        results["officials"] = self.processor.set_text_prompt(
            state=state,
            prompt="referee"
        )
        self.processor.reset_all_prompts(state)

        # Detect ball
        results["ball"] = self.processor.set_text_prompt(
            state=state,
            prompt="soccer ball"
        )

        return results

    def calculate_positions(self, detections):
        """Calculate player positions from bounding boxes"""
        positions = {}

        for team, data in detections.items():
            if team == "ball":
                continue

            boxes = data["boxes"].cpu().numpy()
            # Use bottom center of box as player position
            player_positions = []
            for box in boxes:
                x1, y1, x2, y2 = box
                pos_x = (x1 + x2) / 2
                pos_y = y2  # Bottom of box
                player_positions.append([pos_x, pos_y])

            positions[team] = np.array(player_positions)

        return positions

    def generate_heatmap(self, positions, image_shape):
        """Generate position heatmap"""
        import scipy.ndimage as ndimage

        heatmap = np.zeros(image_shape[:2])

        for pos in positions:
            x, y = int(pos[0]), int(pos[1])
            if 0 <= x < image_shape[1] and 0 <= y < image_shape[0]:
                heatmap[y, x] += 1

        # Apply Gaussian blur for smooth heatmap
        heatmap = ndimage.gaussian_filter(heatmap, sigma=20)

        return heatmap

    def analyze_formation(self, positions):
        """Analyze team formation"""
        if len(positions) == 0:
            return "Unknown"

        # Simple formation detection based on y-positions
        y_positions = positions[:, 1]
        sorted_y = np.sort(y_positions)

        # Group into thirds (defense, midfield, attack)
        thirds = np.array_split(sorted_y, 3)
        formation = "-".join([str(len(third)) for third in thirds])

        return formation
```

---

#### 4.3 Medical/Scientific Imaging

**Use Case**: Cell counting, tissue segmentation, microscopy analysis.

**Implementation**:
```python
class MedicalImagingMode:
    """Medical and scientific image analysis"""

    MEDICAL_PROMPTS = {
        "cell": "cell",
        "nucleus": "nucleus",
        "tissue": "tissue boundary",
        "vessel": "blood vessel",
        "pathology": "abnormal region"
    }

    def __init__(self, processor):
        self.processor = processor

    def preprocess_medical(self, image, modality="microscopy"):
        """
        Preprocess medical images based on modality.

        Args:
            modality: "microscopy", "ct", "mri", "xray"
        """
        if modality == "microscopy":
            # Enhance contrast for cells
            image = ImageEnhance.Contrast(image).enhance(1.3)
            image = ImageEnhance.Sharpness(image).enhance(1.2)

        elif modality == "ct":
            # Apply windowing
            img_array = np.array(image)
            # Soft tissue window
            center, width = 40, 400
            img_array = np.clip(img_array, center - width//2, center + width//2)
            img_array = ((img_array - (center - width//2)) / width * 255).astype(np.uint8)
            image = Image.fromarray(img_array)

        return image

    def segment_cells(self, image, cell_type="cell"):
        """Segment and count cells"""
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(
            state=state,
            prompt=self.MEDICAL_PROMPTS.get(cell_type, cell_type)
        )

        return {
            "count": len(output["scores"]),
            "masks": output["masks"],
            "areas": [mask.sum().item() for mask in output["masks"]]
        }
```

---

### TIER 5: Creative Tools

Image editing and creative applications.

#### 5.1 Background Removal Studio

**Professional-grade background removal with options.**

```python
class BackgroundRemovalStudio:
    """Professional background removal and replacement"""

    def __init__(self, processor):
        self.processor = processor

    def remove_background(self, image, subject_prompt="person", feather_amount=5):
        """
        Remove background with edge feathering.

        Args:
            image: PIL Image
            subject_prompt: What to keep in foreground
            feather_amount: Edge blur amount (pixels)

        Returns:
            RGBA image with transparent background
        """
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(state=state, prompt=subject_prompt)

        # Combine all foreground masks
        if len(output["masks"]) == 0:
            # No subject detected, return original
            return image.convert("RGBA")

        combined_mask = torch.any(output["masks"], dim=0).squeeze()
        mask_np = combined_mask.cpu().numpy().astype(np.uint8) * 255

        # Feather edges
        if feather_amount > 0:
            mask_np = cv2.GaussianBlur(mask_np, (feather_amount*2+1, feather_amount*2+1), 0)

        # Create RGBA
        img_array = np.array(image)
        rgba = np.dstack([img_array, mask_np])

        return Image.fromarray(rgba, "RGBA")

    def replace_background(self, image, subject_prompt, background, blur_bg=False):
        """
        Replace background with another image or color.

        Args:
            background: PIL Image, numpy array, or RGB tuple
        """
        # Get foreground mask
        foreground_rgba = self.remove_background(image, subject_prompt)

        # Prepare background
        if isinstance(background, tuple):
            # Solid color
            bg = Image.new("RGB", image.size, background)
        elif isinstance(background, Image.Image):
            # Resize to match
            bg = background.resize(image.size)
        else:
            bg = Image.fromarray(background)

        # Optional background blur
        if blur_bg:
            bg = bg.filter(ImageFilter.GaussianBlur(15))

        # Composite
        result = Image.alpha_composite(
            bg.convert("RGBA"),
            foreground_rgba
        )

        return result.convert("RGB")

    def apply_background_effect(self, image, subject_prompt, effect="blur"):
        """
        Apply effects to background only.

        Effects: blur, grayscale, pixelate, darken, lighten
        """
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(state=state, prompt=subject_prompt)

        if len(output["masks"]) == 0:
            return image

        # Get foreground mask
        fg_mask = torch.any(output["masks"], dim=0).squeeze().cpu().numpy()
        bg_mask = ~fg_mask

        img_array = np.array(image)

        if effect == "blur":
            blurred = cv2.GaussianBlur(img_array, (21, 21), 0)
            result = np.where(fg_mask[:,:,None], img_array, blurred)

        elif effect == "grayscale":
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            gray_3ch = np.stack([gray, gray, gray], axis=-1)
            result = np.where(fg_mask[:,:,None], img_array, gray_3ch)

        elif effect == "pixelate":
            # Downscale and upscale for pixelation
            h, w = img_array.shape[:2]
            pixelated = cv2.resize(img_array, (w//10, h//10), interpolation=cv2.INTER_NEAREST)
            pixelated = cv2.resize(pixelated, (w, h), interpolation=cv2.INTER_NEAREST)
            result = np.where(fg_mask[:,:,None], img_array, pixelated)

        elif effect == "darken":
            darkened = (img_array * 0.5).astype(np.uint8)
            result = np.where(fg_mask[:,:,None], img_array, darkened)

        else:
            result = img_array

        return Image.fromarray(result.astype(np.uint8))
```

**UI**:
```python
with gr.Tab("Background Studio"):
    gr.Markdown("### Professional Background Removal & Effects")

    with gr.Row():
        bg_input = gr.Image(label="Input Image", type="pil")
        bg_subject = gr.Textbox(label="Subject", value="person")

    with gr.Row():
        bg_mode = gr.Radio(
            choices=["Remove", "Replace", "Effect"],
            value="Remove",
            label="Mode"
        )
        bg_feather = gr.Slider(
            minimum=0,
            maximum=20,
            value=5,
            step=1,
            label="Edge Feather"
        )

    # Replace options
    with gr.Row(visible=False) as replace_options:
        bg_new_image = gr.Image(label="Background Image", type="pil")
        bg_color = gr.ColorPicker(label="Or Solid Color", value="#00FF00")

    # Effect options
    with gr.Row(visible=False) as effect_options:
        bg_effect = gr.Dropdown(
            choices=["blur", "grayscale", "pixelate", "darken"],
            value="blur",
            label="Effect"
        )

    bg_process_btn = gr.Button("Process", variant="primary")
    bg_output = gr.Image(label="Result")
```

---

#### 5.2 Object Removal + Inpainting

**Remove objects and intelligently fill the gaps.**

```python
class ObjectRemovalTool:
    """Remove objects and inpaint seamlessly"""

    def __init__(self, processor, inpainting_model=None):
        self.processor = processor
        self.inpainting_model = inpainting_model or self._load_lama()

    def _load_lama(self):
        """Load LaMa inpainting model"""
        # LaMa: Large Mask Inpainting
        from lama_inpainter import LaMaInpainter
        return LaMaInpainter()

    def remove_object(self, image, object_prompt, dilation_iterations=2):
        """
        Remove object and inpaint the region.

        Args:
            object_prompt: Text description of object to remove
            dilation_iterations: Expand mask for cleaner removal

        Returns:
            Inpainted image
        """
        # Segment object
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(state=state, prompt=object_prompt)

        if len(output["masks"]) == 0:
            return image, "No objects found"

        # Combine all masks for this object
        combined_mask = torch.any(output["masks"], dim=0).squeeze()
        mask_np = combined_mask.cpu().numpy().astype(np.uint8)

        # Dilate mask slightly for cleaner edges
        kernel = np.ones((5, 5), np.uint8)
        mask_dilated = cv2.dilate(mask_np, kernel, iterations=dilation_iterations)

        # Inpaint
        img_array = np.array(image)
        inpainted = self.inpainting_model.inpaint(
            img_array,
            mask_dilated
        )

        return Image.fromarray(inpainted), f"Removed {len(output['masks'])} object(s)"

    def selective_remove(self, image, object_prompt, keep_indices=None):
        """
        Remove specific instances of an object.

        Args:
            keep_indices: List of mask indices to keep (0-indexed)
        """
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(state=state, prompt=object_prompt)

        # Let user select which instances to remove
        if keep_indices is not None:
            # Remove only non-selected masks
            remove_indices = [i for i in range(len(output["masks"])) if i not in keep_indices]
            masks_to_remove = output["masks"][remove_indices]
        else:
            masks_to_remove = output["masks"]

        combined_mask = torch.any(masks_to_remove, dim=0).squeeze()
        mask_np = combined_mask.cpu().numpy().astype(np.uint8)

        # Inpaint
        img_array = np.array(image)
        inpainted = self.inpainting_model.inpaint(img_array, mask_np)

        return Image.fromarray(inpainted)
```

---

#### 5.3 Selective Style Transfer

**Apply neural style transfer to specific objects only.**

```python
class SelectiveStyleTransfer:
    """Apply style transfer to selected regions"""

    def __init__(self, processor):
        self.processor = processor

    def apply_style_to_object(self, image, object_prompt, style_image, strength=0.8):
        """
        Apply style transfer to specific object.

        Args:
            style_image: PIL Image with desired style
            strength: Style transfer strength (0-1)
        """
        # Segment object
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(state=state, prompt=object_prompt)

        if len(output["masks"]) == 0:
            return image

        # Get mask
        mask = torch.any(output["masks"], dim=0).squeeze().cpu().numpy()

        # Extract object region
        img_array = np.array(image)
        object_region = img_array * mask[:,:,None]

        # Apply neural style transfer to object region
        # (Using any style transfer method: NST, AdaIN, etc.)
        styled_region = self._neural_style_transfer(
            object_region,
            style_image,
            strength
        )

        # Composite back
        result = img_array * (1 - mask[:,:,None]) + styled_region * mask[:,:,None]

        return Image.fromarray(result.astype(np.uint8))

    def _neural_style_transfer(self, content, style, strength):
        """
        Placeholder for style transfer implementation.
        Use: pytorch-neural-style, AdaIN, etc.
        """
        # Implement your chosen style transfer method
        pass
```

---

### TIER 6: Moonshots

Cutting-edge experimental features.

#### 6.1 Real-Time AR Overlay System

**Live AR effects on webcam feed.**

```python
class AROverlaySystem:
    """Real-time AR effects using segmentation"""

    def __init__(self, video_predictor):
        self.video_predictor = video_predictor
        self.effects = {
            "sunglasses": self._apply_sunglasses,
            "hat": self._apply_hat,
            "mask": self._apply_mask,
            "background": self._replace_background,
        }

    def run_webcam_ar(self, effect_name="sunglasses"):
        """
        Run AR effect on webcam feed.
        """
        cap = cv2.VideoCapture(0)

        # Initialize tracking on first frame
        ret, first_frame = cap.read()
        session_id = self._init_face_tracking(first_frame)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Get face mask for current frame
            face_mask = self._get_face_mask(session_id, frame)

            # Apply AR effect
            if effect_name in self.effects:
                ar_frame = self.effects[effect_name](frame, face_mask)
            else:
                ar_frame = frame

            cv2.imshow("SAM3 AR", ar_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def _apply_sunglasses(self, frame, face_mask):
        """Overlay sunglasses on face"""
        # Load sunglasses overlay
        sunglasses = Image.open("assets/sunglasses.png")

        # Find face bounding box from mask
        bbox = self._mask_to_bbox(face_mask)

        # Position sunglasses at eye level (top 40% of face)
        x, y, w, h = bbox
        glasses_y = y + int(h * 0.3)
        glasses_h = int(h * 0.3)

        # Resize and overlay
        sunglasses_resized = sunglasses.resize((w, glasses_h))
        frame_pil = Image.fromarray(frame)
        frame_pil.paste(sunglasses_resized, (x, glasses_y), sunglasses_resized)

        return np.array(frame_pil)
```

---

#### 6.2 3D Segmentation + Depth

**Combine segmentation with depth estimation for spatial understanding.**

```python
class Depth3DSegmentation:
    """Combine segmentation with depth estimation"""

    def __init__(self, processor):
        self.processor = processor
        self.depth_model = self._load_depth_model()

    def _load_depth_model(self):
        """Load depth estimation model (Depth Pro, MiDaS, etc.)"""
        from transformers import pipeline
        return pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Large")

    def segment_with_depth(self, image, object_prompt):
        """
        Segment object and estimate its distance.

        Returns:
            masks, depths (in meters for each mask)
        """
        # Segment
        state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(state=state, prompt=object_prompt)

        # Estimate depth
        depth_map = self.depth_model(image)["depth"]
        depth_array = np.array(depth_map)

        # Calculate depth for each mask
        depths = []
        for mask in output["masks"]:
            mask_np = mask.squeeze().cpu().numpy()
            masked_depth = depth_array[mask_np > 0.5]
            avg_depth = np.median(masked_depth) if len(masked_depth) > 0 else 0
            depths.append(avg_depth)

        return output["masks"], depths

    def spatial_query(self, image, prompt, distance_threshold=None):
        """
        Query objects by distance.

        Example: "Find people closer than 3 meters"
        """
        masks, depths = self.segment_with_depth(image, prompt)

        if distance_threshold is not None:
            # Filter by distance
            close_masks = [m for m, d in zip(masks, depths) if d < distance_threshold]
            return close_masks

        return masks, depths
```

---

## Implementation Priority

### Priority Matrix

| Feature | Complexity | Impact | Dev Time | Priority |
|---------|------------|--------|----------|----------|
| **Multi-prompt** | Low | High | 2 hrs | 🔥 P0 |
| **Confidence slider** | Low | Medium | 1 hr | 🔥 P0 |
| **Background removal** | Low | High | 2 hrs | 🔥 P0 |
| **Negative boxes** | Medium | High | 4 hrs | ⚡ P1 |
| **Visual exemplars** | Medium | High | 3 hrs | ⚡ P1 |
| **Batch processing** | Medium | Medium | 4 hrs | ⚡ P1 |
| **Video tracking** | High | Very High | 16 hrs | 🎯 P2 |
| **Video effects** | Medium | High | 8 hrs | 🎯 P2 |
| **Export functionality** | Low | Medium | 2 hrs | 🎯 P2 |
| **SAM3 Agent** | Very High | Revolutionary | 24+ hrs | 🚀 P3 |
| **SAR mode** | Medium | Domain-specific | 8 hrs | 📦 P4 |
| **Sports analytics** | Medium | Domain-specific | 8 hrs | 📦 P4 |
| **AR overlay** | High | Experimental | 16 hrs | 🔬 P5 |
| **3D + Depth** | High | Experimental | 12 hrs | 🔬 P5 |

### Recommended Implementation Order

**Phase 1: Quick Wins (Week 1)**
```
Day 1: Multi-prompt + Confidence slider
Day 2: Background removal basic
Day 3: Export functionality (PNG, JSON)
Day 4: Batch processing
Day 5: Polish UI and testing
```

**Phase 2: Advanced Features (Week 2)**
```
Day 1-2: Negative boxes + Visual exemplars
Day 3-4: Background removal studio (effects)
Day 5: Documentation and examples
```

**Phase 3: Video (Week 3-4)**
```
Week 3: Video tracking implementation
Week 4: Video effects pipeline
```

**Phase 4: Specialization (Month 2)**
```
Week 5-6: Agent mode setup and integration
Week 7: Domain-specific modes (SAR, Sports)
Week 8: Polish and advanced features
```

---

## Technical Deep Dives

### SAM3 Architecture Details

#### Presence Token Innovation

**Problem**: How to distinguish "player in white" from "player in red"?

**Solution**: Presence token that modulates detection scores based on text prompt.

```python
# In SAM3's decoder
presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
out_probs = (out_probs * presence_score).squeeze(-1)

# Result: Detections not matching text get suppressed
```

**Impact**: 40% reduction in false positives compared to SAM2.

---

#### Memory Mechanism (Video)

**How SAM3 tracks objects across frames:**

```
Frame 0: User clicks → Initialize object memory
  ↓
Memory Bank: [Frame 0 features]
  ↓
Frame 1: Cross-attention with memory → Predict mask
  ↓
Memory Bank: [Frame 0, Frame 1]
  ↓
Frame 2: Cross-attention with recent frames → Predict
  ↓
Memory Bank: [Frame 1, Frame 2] (sliding window)
  ↓
...continues...
```

**Key**: Stores up to 7 frames for temporal context.

---

### Performance Optimization

#### CPU Optimization Tips

1. **Reuse Image Encoding** (4x speedup for multi-prompt)
```python
# BAD: Re-encode each time
for prompt in prompts:
    state = processor.set_image(image)  # 4s each!
    processor.set_text_prompt(state, prompt)

# GOOD: Encode once
state = processor.set_image(image)  # 4s once
for prompt in prompts:
    processor.set_text_prompt(state, prompt)  # 0.6s each
    processor.reset_all_prompts(state)
```

2. **Lower Resolution for Real-Time** (3x speedup)
```python
# Default: 1008x1008
processor = Sam3Processor(model, resolution=1008)

# Faster: 512x512 (acceptable quality loss)
processor = Sam3Processor(model, resolution=512)
```

3. **Batch Processing** (More efficient than sequential)
```python
# Process multiple images in batch
images = [Image.open(p) for p in image_paths]
state = processor.set_image_batch(images)
```

---

#### MPS (Apple Silicon) Status

**Current State**: Not supported due to multiple incompatibilities.

**Known Issues**:
1. `grid_sample` crashes with empty tensors
2. `pin_memory()` is CUDA-only
3. `_assert_async` not implemented on MPS
4. Device mismatches in decoder

**Workaround**: Patches applied for CPU operation.

**Future**: May improve with PyTorch updates or Meta optimizations.

---

### API Reference Quick Guide

#### Core Methods

```python
# Initialize
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model(device="cpu", load_from_HF=True)
processor = Sam3Processor(model, device="cpu", confidence_threshold=0.5)

# Basic usage
state = processor.set_image(image)  # PIL Image
output = processor.set_text_prompt(state=state, prompt="person")

# Results
masks = output["masks"]       # [N, 1, H, W] boolean tensor
boxes = output["boxes"]       # [N, 4] bounding boxes [x1,y1,x2,y2]
scores = output["scores"]     # [N] confidence scores
logits = output["masks_logits"]  # Raw logits

# Advanced
processor.add_geometric_prompt(box=[cx,cy,w,h], label=True, state=state)
processor.reset_all_prompts(state)
processor.set_confidence_threshold(0.7, state)
```

#### Video Methods

```python
from sam3.model_builder import build_sam3_video_predictor

predictor = build_sam3_video_predictor()

# Start session
response = predictor.handle_request({
    "type": "start_session",
    "resource_path": "video.mp4"
})
session_id = response["session_id"]

# Add prompt
predictor.handle_request({
    "type": "add_prompt",
    "session_id": session_id,
    "frame_index": 0,
    "text": "person in red"
})

# Propagate
for result in predictor.handle_stream_request({
    "type": "propagate_in_video",
    "session_id": session_id
}):
    frame_idx = result["frame_idx"]
    masks = result["masks"]
```

---

## Research Findings

### Comparison with Other Models

| Model | Text Prompts | Video | Open Vocab | Speed | Quality |
|-------|--------------|-------|------------|-------|---------|
| **SAM3** | ✅ 270K concepts | ✅ Native | ✅ Best | Medium | Excellent |
| SAM2 | ❌ No | ✅ Native | ❌ Visual only | Fast | Excellent |
| SAM | ❌ No | ❌ No | ❌ Visual only | Medium | Excellent |
| Grounded-SAM | ✅ Via DINO | ❌ No | ✅ Good | Slow | Very Good |
| DINO-X | ✅ Yes | ❌ No | ✅ Good | Medium | Good |

---

### Benchmarks

**SA-CO/Gold Dataset** (270K concepts):
- Human: 72.8 cgF1
- **SAM3: 54.1 cgF1** (75% of human)
- OWLv2: 24.6 cgF1
- DINO-X: 21.3 cgF1
- Gemini 2.5: 13.0 cgF1

**Video Tracking** (SA-V test):
- Human: 53.1 cgF1
- **SAM3: 30.3 cgF1**

---

### Real-World Applications Survey

Based on research, here are production applications using SAM/SAM2/SAM3:

**Consumer Apps**:
- Remove.bg (background removal) - 550M+ users
- Photoroom (product photography) - AI backgrounds
- Clipdrop (Jasper.ai) - content creation
- Canva - design workflow integration

**Professional Tools**:
- Adobe Photoshop - Generative Fill with SAM
- X-AnyLabeling - annotation with text prompts
- Roboflow - sports analytics toolkit
- MedSAM - medical imaging (Nature Communications 2024)

**Research/Open Source**:
- Grounded-SAM-2 - text-to-video tracking
- Track-Anything - multi-object tracking
- ProPainter - video inpainting
- IOPaint - open source removal tool
- SamGeo - geospatial segmentation

---

## Resources

### Official SAM3

- **GitHub**: https://github.com/facebookresearch/sam3
- **Paper**: https://arxiv.org/abs/2511.16719
- **Hugging Face**: https://huggingface.co/facebook/sam3
- **Demo**: https://ai.meta.com/sam3/
- **Blog**: https://ai.meta.com/blog/segment-anything-model-3/

### Documentation

- `SAM3_REFERENCE.md` - Mac development guide (this repo)
- `webcam_app.py` - Current implementation
- `examples/` - Official SAM3 notebooks

### Key Integrations

- **Grounded-SAM**: https://github.com/IDEA-Research/Grounded-Segment-Anything
- **Lang-SAM**: https://github.com/luca-medeiros/lang-segment-anything
- **Track-Anything**: https://github.com/gaomingqi/Track-Anything
- **SAMURAI**: https://github.com/yangchris11/samurai

### Related Tools

- **MobileSAM**: https://github.com/ChaoningZhang/MobileSAM (mobile deployment)
- **FastSAM**: https://github.com/CASIA-IVA-Lab/FastSAM (50x faster)
- **SAM-HQ**: https://github.com/SysCV/sam-hq (high-quality masks)
- **MedSAM**: https://github.com/bowang-lab/MedSAM (medical imaging)

### Datasets

- **SA-CO/Gold**: 270K concepts, human baseline
- **SA-V**: 51K videos, 643K masks
- **COCO**: Standard object detection
- **LVIS**: Long-tail object categories

---

## Next Steps

### Immediate Actions

1. **Review this document** with stakeholders
2. **Prioritize features** based on use case
3. **Set up development environment** for chosen features
4. **Create feature branches** for parallel development

### Phase 1 Checklist (Week 1)

- [ ] Implement multi-prompt support
- [ ] Add confidence threshold slider
- [ ] Create color-coded visualization
- [ ] Add export to PNG/JSON
- [ ] Test with various image types
- [ ] Update UI with new features
- [ ] Document API changes

### Phase 2 Goals (Week 2-3)

- [ ] Negative box prompts
- [ ] Visual exemplar mode
- [ ] Background removal studio
- [ ] Batch processing
- [ ] Progress indicators
- [ ] Error handling improvements

### Long-Term Vision (Month 2+)

- [ ] Video tracking integration
- [ ] Agent mode setup
- [ ] Domain-specific modes
- [ ] Mobile/web deployment
- [ ] API server for integration
- [ ] Plugin system for extensions

---

## Conclusion

SAM3 represents a **10x expansion** in capability from the current implementation. The path forward offers both quick wins (multi-prompt, confidence slider) and revolutionary features (agent mode, video tracking).

Recommended approach:
1. **Start with P0 features** for immediate impact
2. **Build toward video** as the next major milestone
3. **Experiment with agent mode** for differentiation
4. **Specialize** based on primary use case (SAR, creative, analytics)

The foundation is solid. The potential is immense. Time to build.

---

*Document created: December 31, 2024*
*Next review: After Phase 1 implementation*
