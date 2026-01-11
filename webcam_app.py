import os
import sys
import functools
import time

# Enable MPS fallback to CPU for unsupported ops (must be set before importing torch)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import numpy as np
import gradio as gr
from PIL import Image, ImageDraw, ImageFont
import copy
import json
import tempfile
import shutil
from pathlib import Path
import pycocotools.mask as mask_utils
import cv2

# ============== MAC VIDEO COMPATIBILITY PATCHES ==============
# These patches enable SAM3 video model to run on Mac (CPU/MPS)
# Must be applied BEFORE importing SAM3 modules
# Based on SAM2 MPS support patterns (PRs #192, #495, #567)

# Detect device - Force CPU for SAM3 video model due to MPS incompatibilities
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    # Force CPU on Mac - MPS has too many incompatible ops for SAM3 video model
    return "cpu"

VIDEO_DEVICE = get_device()

# 1. DeviceSafeAutocast - wraps torch.autocast to be device-aware
_original_autocast = torch.autocast

class DeviceSafeAutocast:
    """Autocast wrapper that gracefully handles non-CUDA devices."""
    def __init__(self, device_type="cuda", dtype=torch.bfloat16, enabled=True, **kwargs):
        self.device_type = device_type
        self.dtype = dtype
        self.kwargs = kwargs
        # Only enable if explicitly enabled AND CUDA is requested AND available
        # Respect the enabled parameter from caller (e.g., enabled=False means disabled)
        self.enabled = enabled and (device_type == "cuda" and torch.cuda.is_available())
        if self.enabled:
            self._context = _original_autocast(device_type, dtype=dtype, enabled=enabled, **kwargs)
        else:
            self._context = None

    def __enter__(self):
        if self._context:
            return self._context.__enter__()
        return self

    def __exit__(self, *args):
        if self._context:
            return self._context.__exit__(*args)
        return None

    def __call__(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper

# Apply autocast patch
torch.autocast = DeviceSafeAutocast

# 2. Safe pin_memory - disable on non-CUDA devices
_original_pin_memory = torch.Tensor.pin_memory

def safe_pin_memory(self, device=None):
    """Pin memory only on CUDA, return self on other devices."""
    if torch.cuda.is_available():
        return _original_pin_memory(self, device)
    return self

torch.Tensor.pin_memory = safe_pin_memory

# 3. Safe scaled_dot_product_attention - align dtypes
import torch.nn.functional as F
_original_sdpa = F.scaled_dot_product_attention

def safe_scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
    """Ensure q/k/v have matching dtypes to avoid MPS errors."""
    if query.dtype != key.dtype:
        key = key.to(dtype=query.dtype)
    if query.dtype != value.dtype:
        value = value.to(dtype=query.dtype)
    return _original_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)

F.scaled_dot_product_attention = safe_scaled_dot_product_attention

# 4. Patch .cuda() calls to use CPU on Mac (MPS has too many incompatibilities with SAM3)
_original_cuda = torch.Tensor.cuda

def safe_cuda(self, device=None, non_blocking=False):
    """Redirect .cuda() to CPU on Mac (MPS has incompatibilities)."""
    if torch.cuda.is_available():
        return _original_cuda(self, device, non_blocking)
    # On Mac, force CPU to avoid MPS device mismatches
    return self.to(device="cpu")

torch.Tensor.cuda = safe_cuda

# 4b. Patch .half() and .bfloat16() to use float32 on CPU (half precision causes dtype mismatches)
_original_half = torch.Tensor.half
_original_bfloat16 = torch.Tensor.bfloat16

def safe_half(self, memory_format=None):
    """Use float32 instead of float16 on CPU to avoid dtype mismatches."""
    if torch.cuda.is_available():
        return _original_half(self) if memory_format is None else _original_half(self, memory_format=memory_format)
    # On CPU, use float32 to avoid dtype mismatches with model weights
    return self.float()

def safe_bfloat16(self, memory_format=None):
    """Use float32 instead of bfloat16 on CPU to avoid dtype mismatches."""
    if torch.cuda.is_available():
        return _original_bfloat16(self) if memory_format is None else _original_bfloat16(self, memory_format=memory_format)
    # On CPU, use float32 to avoid dtype mismatches with model weights
    return self.float()

torch.Tensor.half = safe_half
torch.Tensor.bfloat16 = safe_bfloat16

# 4c. Patch .to() to intercept dtype conversions to bfloat16/float16 on non-CUDA devices
# This catches explicit calls like tensor.to(torch.bfloat16) which bypass the .bfloat16() patch
_original_to = torch.Tensor.to

def safe_to(self, *args, **kwargs):
    """Intercept .to() calls that convert to bfloat16/float16 on non-CUDA devices."""
    if not torch.cuda.is_available():
        # Check if dtype is being set to bfloat16 or float16
        dtype_to_check = None

        # Check positional args - first arg could be device or dtype
        if args:
            first_arg = args[0]
            if first_arg in (torch.bfloat16, torch.float16, torch.half):
                dtype_to_check = first_arg
            elif len(args) > 1 and args[1] in (torch.bfloat16, torch.float16, torch.half):
                dtype_to_check = args[1]

        # Check kwargs
        if 'dtype' in kwargs and kwargs['dtype'] in (torch.bfloat16, torch.float16, torch.half):
            dtype_to_check = kwargs['dtype']

        # If trying to convert to half precision, use float32 instead
        if dtype_to_check is not None:
            # Rebuild args/kwargs with float32 instead
            new_args = list(args)
            new_kwargs = dict(kwargs)

            for i, arg in enumerate(new_args):
                if arg in (torch.bfloat16, torch.float16, torch.half):
                    new_args[i] = torch.float32

            if 'dtype' in new_kwargs and new_kwargs['dtype'] in (torch.bfloat16, torch.float16, torch.half):
                new_kwargs['dtype'] = torch.float32

            return _original_to(self, *new_args, **new_kwargs)

    return _original_to(self, *args, **kwargs)

torch.Tensor.to = safe_to

# 4d. Patch torch.tensor and other tensor creation functions to avoid half-precision dtypes on CPU
_original_tensor = torch.tensor
_original_zeros = torch.zeros
_original_ones = torch.ones
_original_empty = torch.empty
_original_full = torch.full
_original_rand = torch.rand
_original_randn = torch.randn
_original_zeros_like = torch.zeros_like
_original_ones_like = torch.ones_like
_original_empty_like = torch.empty_like

def _safe_dtype_kwargs(kwargs):
    """Convert half-precision dtype to float32 on non-CUDA devices."""
    if not torch.cuda.is_available():
        if 'dtype' in kwargs and kwargs['dtype'] in (torch.bfloat16, torch.float16, torch.half):
            kwargs = dict(kwargs)
            kwargs['dtype'] = torch.float32
    return kwargs

def safe_tensor(*args, **kwargs):
    return _original_tensor(*args, **_safe_dtype_kwargs(kwargs))

def safe_zeros(*args, **kwargs):
    return _original_zeros(*args, **_safe_dtype_kwargs(kwargs))

def safe_ones(*args, **kwargs):
    return _original_ones(*args, **_safe_dtype_kwargs(kwargs))

def safe_empty(*args, **kwargs):
    return _original_empty(*args, **_safe_dtype_kwargs(kwargs))

def safe_full(*args, **kwargs):
    return _original_full(*args, **_safe_dtype_kwargs(kwargs))

def safe_rand(*args, **kwargs):
    return _original_rand(*args, **_safe_dtype_kwargs(kwargs))

def safe_randn(*args, **kwargs):
    return _original_randn(*args, **_safe_dtype_kwargs(kwargs))

def safe_zeros_like(input, **kwargs):
    return _original_zeros_like(input, **_safe_dtype_kwargs(kwargs))

def safe_ones_like(input, **kwargs):
    return _original_ones_like(input, **_safe_dtype_kwargs(kwargs))

def safe_empty_like(input, **kwargs):
    return _original_empty_like(input, **_safe_dtype_kwargs(kwargs))

torch.tensor = safe_tensor
torch.zeros = safe_zeros
torch.ones = safe_ones
torch.empty = safe_empty
torch.full = safe_full
torch.rand = safe_rand
torch.randn = safe_randn
torch.zeros_like = safe_zeros_like
torch.ones_like = safe_ones_like
torch.empty_like = safe_empty_like

# Also patch nn.Module.cuda()
_original_module_cuda = torch.nn.Module.cuda

def safe_module_cuda(self, device=None):
    """Redirect module.cuda() to CPU on Mac."""
    if torch.cuda.is_available():
        return _original_module_cuda(self, device)
    # On Mac, force CPU to avoid MPS device mismatches
    return self.to(device="cpu")

torch.nn.Module.cuda = safe_module_cuda

# 5. Patch torch.amp.autocast as well (used in decoder.py)
if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
    _original_amp_autocast = torch.amp.autocast

    class DeviceSafeAmpAutocast:
        def __init__(self, device_type="cuda", enabled=True, **kwargs):
            # Respect the enabled parameter from caller (e.g., enabled=False means disabled)
            self._should_enable = enabled and (device_type == "cuda" and torch.cuda.is_available())
            if self._should_enable:
                self._context = _original_amp_autocast(device_type, enabled=enabled, **kwargs)
            else:
                self._context = None

        def __enter__(self):
            if self._context:
                return self._context.__enter__()
            return self

        def __exit__(self, *args):
            if self._context:
                return self._context.__exit__(*args)
            return None

        def __call__(self, func):
            """Support decorator usage: @torch.amp.autocast(...)"""
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                with self:
                    return func(*args, **kwargs)
            return wrapper

    torch.amp.autocast = DeviceSafeAmpAutocast

# 6. Patch torch.cuda logging functions (used in sam3_video_predictor.py for logging)
if not torch.cuda.is_available():
    # These functions are called for logging/debugging, return safe defaults
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_arch_list = lambda: []
    torch.cuda.memory_allocated = lambda device=None: 0
    torch.cuda.memory_reserved = lambda device=None: 0
    torch.cuda.max_memory_allocated = lambda device=None: 0
    torch.cuda.max_memory_reserved = lambda device=None: 0

    # Mock device properties
    class MockDeviceProperties:
        def __init__(self):
            self.name = VIDEO_DEVICE.upper()
            self.major = 0
            self.minor = 0
            self.total_memory = 0
            self.multi_processor_count = 0

        def __repr__(self):
            return f"MockDeviceProperties(name='{self.name}', device='{VIDEO_DEVICE}')"

    torch.cuda.get_device_properties = lambda device=None: MockDeviceProperties()

# 7. Patch torch._assert_async for non-CUDA devices (used in geometry_encoders.py, sam3_image.py)
if hasattr(torch, '_assert_async'):
    _original_assert_async = torch._assert_async

    def safe_assert_async(cond, msg=""):
        """Synchronous assert for non-CUDA devices."""
        if not torch.cuda.is_available():
            # On CPU/MPS, perform synchronous assert
            if isinstance(cond, torch.Tensor):
                assert cond.all().item(), msg
            else:
                assert cond, msg
        else:
            _original_assert_async(cond, msg)

    torch._assert_async = safe_assert_async

print(f"[Mac Video Patches] Device: {VIDEO_DEVICE}, CUDA available: {torch.cuda.is_available()}")

# ============== END MAC VIDEO PATCHES ==============

# 20-color palette for per-mask visualization (from SAM3 color_map.py)
COLORS = [
    (255, 255, 0),    # Yellow
    (0, 255, 0),      # Lime
    (0, 255, 255),    # Cyan
    (255, 0, 255),    # Magenta
    (255, 0, 0),      # Red
    (255, 127, 0),    # Orange
    (127, 255, 0),    # Chartreuse
    (0, 255, 127),    # Spring Green
    (255, 0, 127),    # Rose
    (127, 0, 255),    # Violet
    (192, 255, 0),    # Electric Lime
    (255, 192, 0),    # Vivid Orange
    (0, 255, 192),    # Turquoise
    (192, 0, 255),    # Bright Violet
    (255, 0, 192),    # Bright Pink
    (255, 64, 0),     # Fiery Orange
    (64, 255, 0),     # Bright Chartreuse
    (0, 255, 64),     # Malachite Green
    (64, 0, 255),     # Deep Violet
    (255, 0, 64),     # Hot Pink
]

# --- MOCKS for triton (not available on Mac) ---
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
setup_mocks()

# --- FIX for MPS grid_sample bug with empty tensors ---
# MPS crashes on grid_sample when input has zero-sized dimensions
# This patch falls back to CPU for empty tensor cases
_original_grid_sample = torch.nn.functional.grid_sample

def _patched_grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
    # Check for empty tensors that crash MPS
    if input.numel() == 0 or grid.numel() == 0:
        # Return empty tensor with correct shape
        batch_size = input.shape[0]
        channels = input.shape[1]
        out_h = grid.shape[1]
        out_w = grid.shape[2]
        return torch.zeros(batch_size, channels, out_h, out_w,
                          dtype=input.dtype, device=input.device)

    # For MPS with problematic shapes, fall back to CPU
    if input.device.type == 'mps' and (grid.shape[1] == 0 or grid.shape[2] == 0):
        input_cpu = input.cpu()
        grid_cpu = grid.cpu()
        result = _original_grid_sample(input_cpu, grid_cpu, mode, padding_mode, align_corners)
        return result.to(input.device)

    return _original_grid_sample(input, grid, mode, padding_mode, align_corners)

torch.nn.functional.grid_sample = _patched_grid_sample
# -----------------------------------

try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
except ImportError:
    print("Error importing SAM 3")
    sys.exit(1)

# NOTE: MPS has multiple incompatibilities with SAM3 (grid_sample, pin_memory, _assert_async, device mismatches)
# Using CPU for now until SAM3 adds proper MPS support
DEVICE = "cpu"

# Global Model
class GlobalSAM:
    def __init__(self):
        self.model = None
        self.processor = None
        self.last_state = None  # Store state for box refinement
        self.last_image = None  # Store original image for re-rendering
        self.last_prompts = None  # Store prompts used
        self.pending_boxes = []  # Boxes waiting to be applied: [(x1,y1,x2,y2,is_positive), ...]

    def load(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        bpe_path = os.path.join(base_dir, "sam3", "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz")
        print(f"LOADING SAM 3... Device: {DEVICE}")
        self.model = build_sam3_image_model(device=DEVICE, load_from_HF=True, bpe_path=bpe_path)
        self.processor = Sam3Processor(self.model, device=DEVICE)
        print("SAM 3 READY.")

    def clear_pending_boxes(self):
        self.pending_boxes = []

    def add_pending_box(self, x1, y1, x2, y2, is_positive):
        """Add a box to pending list. Coordinates are in pixels."""
        # Ensure x1 < x2 and y1 < y2
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        self.pending_boxes.append((x1, y1, x2, y2, is_positive))

sam = GlobalSAM()
sam.load()


# ============== VIDEO SEGMENTATION ==============

class VideoSegmentationApp:
    """Handles video tracking with SAM3 video model."""

    def __init__(self):
        self.video_predictor = None
        self.active_session_id = None
        self.video_path = None
        self.frames = []  # List of PIL Images
        self.frame_masks = {}  # {frame_idx: {obj_id: mask}}
        self.tracked_objects = {}  # {obj_id: {"prompt": str, "color": tuple}}
        self.total_frames = 0
        self.fps = 30
        self.loaded = False

    def load_video_model(self):
        """Lazy-load the video model (it's heavy ~4GB)."""
        if self.loaded:
            return True

        try:
            print("Loading SAM3 Video Model on CPU (MPS has too many incompatibilities)...")

            # Force CPU for video model by temporarily disabling our cuda patch
            # The video model has too many MPS-incompatible operations
            global _original_module_cuda

            # Temporarily override to force CPU
            def force_cpu_cuda(self, device=None):
                return self.to(device="cpu")

            old_patch = torch.nn.Module.cuda
            torch.nn.Module.cuda = force_cpu_cuda

            from sam3.model.sam3_video_predictor import Sam3VideoPredictor

            base_dir = os.path.dirname(os.path.abspath(__file__))
            bpe_path = os.path.join(base_dir, "sam3", "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz")

            self.video_predictor = Sam3VideoPredictor(
                bpe_path=bpe_path,
                apply_temporal_disambiguation=True,
            )

            # Restore patch
            torch.nn.Module.cuda = old_patch

            self.loaded = True
            print("SAM3 Video Model loaded on CPU")
            return True
        except Exception as e:
            print(f"Error loading video model: {e}")
            import traceback
            traceback.print_exc()
            return False

    def extract_frames(self, video_path, max_frames=300):
        """Extract frames from video file."""
        self.frames = []
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample frames if video is too long
        step = max(1, total // max_frames)

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0 and len(self.frames) < max_frames:
                # Convert BGR to RGB and to PIL
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frames.append(Image.fromarray(rgb))

            frame_idx += 1

        cap.release()
        self.total_frames = len(self.frames)
        self.video_path = video_path
        print(f"Extracted {self.total_frames} frames from video (fps={self.fps:.1f})")
        return self.total_frames

    def start_session(self, video_path):
        """Start a new tracking session."""
        if not self.load_video_model():
            raise RuntimeError("Failed to load video model")

        # Close any existing session
        if self.active_session_id:
            try:
                self.video_predictor.close_session(self.active_session_id)
            except:
                pass

        # Reset state
        self.frame_masks = {}
        self.tracked_objects = {}

        # Extract frames for UI display
        self.extract_frames(video_path)

        # Start SAM3 session
        response = self.video_predictor.start_session(resource_path=video_path)
        self.active_session_id = response["session_id"]
        print(f"Started video session: {self.active_session_id}")
        return self.active_session_id

    def add_text_prompt(self, frame_idx, text_prompt, obj_id=None):
        """Add a text prompt on a specific frame."""
        if not self.active_session_id:
            raise RuntimeError("No active session. Start a session first.")

        result = self.video_predictor.add_prompt(
            session_id=self.active_session_id,
            frame_idx=frame_idx,
            text=text_prompt,
            obj_id=obj_id
        )

        # Track this object
        if obj_id is None:
            obj_id = len(self.tracked_objects)
        # obj_id could be string or int - ensure we use int for modulo
        try:
            obj_id_int = int(obj_id) if isinstance(obj_id, str) else obj_id
        except (ValueError, TypeError):
            obj_id_int = hash(obj_id)  # Use hash for non-numeric strings
        color = COLORS[abs(obj_id_int) % len(COLORS)]
        self.tracked_objects[obj_id] = {"prompt": text_prompt, "color": color}

        return result

    def propagate(self, direction="both", progress_callback=None):
        """Propagate prompts through the video."""
        if not self.active_session_id:
            raise RuntimeError("No active session")

        results = []
        debug_logged = False
        for result in self.video_predictor.propagate_in_video(
            session_id=self.active_session_id,
            propagation_direction=direction,
            start_frame_idx=None,
            max_frame_num_to_track=None,
        ):
            frame_idx = result["frame_index"]
            outputs = result["outputs"]

            # Debug: log structure once
            if not debug_logged:
                print(f"[DEBUG propagate] result keys: {list(result.keys())}")
                print(f"[DEBUG propagate] outputs type: {type(outputs)}")
                if isinstance(outputs, dict) and len(outputs) > 0:
                    first_key = list(outputs.keys())[0]
                    first_val = outputs[first_key]
                    print(f"[DEBUG propagate] first output: key={first_key} ({type(first_key)}), val type={type(first_val)}")
                    if isinstance(first_val, dict):
                        print(f"[DEBUG propagate] first val keys: {list(first_val.keys())}")
                debug_logged = True

            # Store masks for this frame
            self.frame_masks[frame_idx] = outputs
            results.append(result)

            if progress_callback:
                progress_callback(frame_idx, self.total_frames)

        return results

    def get_frame_with_overlay(self, frame_idx):
        """Get a frame with mask overlays."""
        try:
            if frame_idx < 0 or frame_idx >= len(self.frames):
                return None

            frame = self.frames[frame_idx].copy().convert("RGBA")
            overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))

            if frame_idx not in self.frame_masks:
                return frame.convert("RGB")  # Return frame without overlay
        except Exception as e:
            print(f"[WARNING] Error setting up frame {frame_idx}: {e}")
            return self.frames[frame_idx].copy() if frame_idx < len(self.frames) else None

        try:
            # Process masks with comprehensive error handling
            outputs = self.frame_masks[frame_idx]

            # Debug: log structure on first frame with issues
            if frame_idx == 38:  # First frame with errors
                print(f"[DEBUG] outputs type: {type(outputs)}")
                if isinstance(outputs, dict):
                    for k, v in list(outputs.items())[:2]:
                        print(f"[DEBUG]   key={k} ({type(k)}), value type={type(v)}")
                        if isinstance(v, dict):
                            print(f"[DEBUG]     value keys: {list(v.keys())[:5]}")

            # Handle different output formats
            if not isinstance(outputs, dict):
                print(f"[WARNING] Frame {frame_idx}: outputs is {type(outputs)}, not dict")
                return frame.convert("RGB")

            # outputs is a dict with obj_id -> mask data
            for obj_id, mask_data in outputs.items():
                try:
                    if obj_id in self.tracked_objects:
                        color = self.tracked_objects[obj_id]["color"]
                    else:
                        # obj_id could be string or int - ensure we use int for modulo
                        try:
                            obj_id_int = int(obj_id) if isinstance(obj_id, str) else obj_id
                        except (ValueError, TypeError):
                            obj_id_int = hash(obj_id)  # Use hash for non-numeric strings
                        color = COLORS[abs(obj_id_int) % len(COLORS)]

                    # Ensure color is a valid RGB tuple
                    if not isinstance(color, (tuple, list)) or len(color) < 3:
                        color = (255, 255, 0)  # Default to yellow
                    color_rgba = (color[0], color[1], color[2], 100)
                except Exception as color_err:
                    print(f"[DEBUG] Color error for obj_id {obj_id}: {color_err}, mask_data type: {type(mask_data)}")
                    color_rgba = (255, 255, 0, 100)  # Default yellow with alpha

                # Get mask tensor - handle different mask_data formats
                if isinstance(mask_data, dict):
                    mask = mask_data.get("mask", None)
                elif isinstance(mask_data, (torch.Tensor, np.ndarray)):
                    mask = mask_data
                else:
                    mask = None

                if mask is not None:
                    if isinstance(mask, torch.Tensor):
                        mask = mask.cpu().numpy()
                    if mask.ndim > 2:
                        mask = mask.squeeze()

                    # Skip empty masks (0 in any dimension)
                    if mask.size == 0 or 0 in mask.shape:
                        continue

                    # Resize mask to frame size if needed
                    if mask.shape != (frame.height, frame.width):
                        # Extra safety check before resize
                        if mask.shape[0] > 0 and mask.shape[1] > 0:
                            mask_resized = cv2.resize(
                                mask.astype(np.float32),
                                (frame.width, frame.height),
                                interpolation=cv2.INTER_NEAREST
                            )
                        else:
                            continue  # Skip invalid masks
                    else:
                        mask_resized = mask

                    mask_u8 = (mask_resized > 0.5).astype(np.uint8) * 255
                    color_layer = Image.new("RGBA", frame.size, color_rgba)
                    overlay.paste(color_layer, (0, 0), Image.fromarray(mask_u8, "L"))

            return Image.alpha_composite(frame, overlay).convert("RGB")
        except Exception as e:
            print(f"[WARNING] Error processing masks for frame {frame_idx}: {e}")
            # Return frame without overlay on error
            return frame.convert("RGB") if frame else None

    def close_session(self):
        """Close the current session."""
        if self.active_session_id and self.video_predictor:
            self.video_predictor.close_session(self.active_session_id)
            self.active_session_id = None

    def export_video(self, output_path):
        """Export tracked video with overlays."""
        if not self.frames:
            raise RuntimeError("No frames to export")

        # Get frame size
        w, h = self.frames[0].size

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (w, h))

        for i in range(len(self.frames)):
            frame_with_overlay = self.get_frame_with_overlay(i)
            if frame_with_overlay:
                # Convert RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(np.array(frame_with_overlay), cv2.COLOR_RGB2BGR)
                out.write(frame_bgr)

        out.release()
        return output_path


# Global video app instance (lazy-loaded)
video_app = VideoSegmentationApp()


def parse_prompts(prompt_text):
    """Parse comma or newline separated prompts."""
    # Split by comma or newline
    prompts = []
    for line in prompt_text.replace(',', '\n').split('\n'):
        p = line.strip()
        if p:
            prompts.append(p)
    return prompts if prompts else ["person"]  # Default fallback


def render_with_masks_and_boxes(image, state, prompts, confidence_threshold, show_boxes, pending_boxes=None):
    """Render image with masks, bounding boxes, and pending box overlays."""
    result = image.convert("RGBA")
    overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    legend_lines = []
    total_count = 0

    # Extract outputs from state
    masks = state.get("masks", None)
    boxes = state.get("boxes", None)
    scores = state.get("scores", None)

    if masks is not None:
        if isinstance(masks, torch.Tensor):
            masks = masks.cpu().numpy()
        if isinstance(boxes, torch.Tensor):
            boxes = boxes.cpu().numpy()
        if isinstance(scores, torch.Tensor):
            scores = scores.cpu().numpy()

        # Use first prompt's color (box refinement applies to combined result)
        color_rgb = COLORS[0]
        color_rgba = (*color_rgb, 100)

        for i, mask in enumerate(masks):
            score = scores[i] if scores is not None and i < len(scores) else 1.0

            if score < confidence_threshold:
                continue

            if mask.ndim > 2:
                mask = mask.squeeze()
            if not np.any(mask > 0.5):
                continue

            # Draw mask overlay
            mask_u8 = (mask > 0.5).astype(np.uint8) * 255
            color_layer = Image.new("RGBA", result.size, color_rgba)
            overlay.paste(color_layer, (0, 0), Image.fromarray(mask_u8, "L"))

            # Draw bounding box if enabled
            if show_boxes and boxes is not None and i < len(boxes):
                box = boxes[i]
                x1, y1, x2, y2 = box
                draw.rectangle([x1, y1, x2, y2], outline=(*color_rgb, 255), width=3)
                label = f"{score:.2f}"
                draw.text((x1 + 2, y1 + 2), label, fill=(*color_rgb, 255))

            total_count += 1

    # Draw pending boxes (not yet applied)
    if pending_boxes:
        for (x1, y1, x2, y2, is_positive) in pending_boxes:
            box_color = (0, 255, 0, 200) if is_positive else (255, 0, 0, 200)  # Green=include, Red=exclude
            draw.rectangle([x1, y1, x2, y2], outline=box_color, width=4)
            label = "+" if is_positive else "-"
            draw.text((x1 + 4, y1 + 4), label, fill=box_color)

    final = Image.alpha_composite(result, overlay).convert("RGB")
    return final, total_count


def segment_image(image, prompt_text, confidence_threshold=0.5, show_boxes=True):
    """Segment image with multiple prompts. Encodes image once, queries multiple times."""
    prompts = parse_prompts(prompt_text)
    print(f"Processing request: Prompts={prompts}, Confidence={confidence_threshold}, Boxes={show_boxes}")

    if image is None:
        print("Error: Image is None")
        return None, "⚠️ No image captured. Click the 📷 camera icon to take a snapshot first, THEN click Segment.", ""

    print(f"Image received: {image.size if hasattr(image, 'size') else 'unknown size'}")

    try:
        import time

        # Clear any pending boxes from previous session
        sam.clear_pending_boxes()

        # Encode image ONCE (expensive ~4s)
        t0 = time.time()
        state = sam.processor.set_image(image)
        encode_time = time.time() - t0
        print(f"Image encoded in {encode_time:.2f}s")

        # Create overlay
        result = image.convert("RGBA")
        overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Results per prompt
        legend_lines = []
        total_count = 0

        # Process each prompt (cheap ~0.6s each, reuses encoding)
        for prompt_idx, prompt in enumerate(prompts):
            t1 = time.time()

            # Reset prompts but keep image encoding
            if prompt_idx > 0:
                sam.processor.reset_all_prompts(state)  # Modifies state in place

            output = sam.processor.set_text_prompt(state=state, prompt=prompt)
            infer_time = time.time() - t1
            print(f"  '{prompt}' inference: {infer_time:.2f}s")

            # Extract outputs
            masks = output["masks"]
            boxes = output.get("boxes", None)
            scores = output.get("scores", None)

            if isinstance(masks, torch.Tensor):
                masks = masks.cpu().numpy()
            if isinstance(boxes, torch.Tensor):
                boxes = boxes.cpu().numpy()
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()

            # Color for this prompt (each prompt gets one color)
            color_rgb = COLORS[prompt_idx % len(COLORS)]
            color_rgba = (*color_rgb, 100)

            # Filter and visualize masks for this prompt
            prompt_count = 0
            for i, mask in enumerate(masks):
                score = scores[i] if scores is not None and i < len(scores) else 1.0

                if score < confidence_threshold:
                    continue

                if mask.ndim > 2:
                    mask = mask.squeeze()
                if not np.any(mask > 0.5):
                    continue

                # Draw mask overlay
                mask_u8 = (mask > 0.5).astype(np.uint8) * 255
                color_layer = Image.new("RGBA", result.size, color_rgba)
                overlay.paste(color_layer, (0, 0), Image.fromarray(mask_u8, "L"))

                # Draw bounding box if enabled
                if show_boxes and boxes is not None and i < len(boxes):
                    box = boxes[i]
                    x1, y1, x2, y2 = box
                    draw.rectangle([x1, y1, x2, y2], outline=(*color_rgb, 255), width=3)
                    label = f"{prompt[:8]}:{score:.2f}"
                    draw.text((x1 + 2, y1 + 2), label, fill=(*color_rgb, 255))

                prompt_count += 1
                total_count += 1

            # Build legend entry with color indicator
            color_name = f"#{color_rgb[0]:02x}{color_rgb[1]:02x}{color_rgb[2]:02x}"
            legend_lines.append(f"■ {prompt}: {prompt_count} [{color_name}]")

        final = Image.alpha_composite(result, overlay).convert("RGB")

        # Save state for box refinement
        sam.last_state = state
        sam.last_image = image.copy()
        sam.last_prompts = prompts

        # Build status with legend
        if total_count == 0:
            status = f"No objects found above {confidence_threshold:.0%} confidence."
        else:
            legend = "\n".join(legend_lines)
            status = f"Found {total_count} total | Encoded: {encode_time:.1f}s\n{legend}"

        box_info = "Ready for box refinement. Draw boxes on result to include (+) or exclude (-) regions."
        return final, status, box_info

    except Exception as e:
        import traceback
        traceback.print_exc()
        return image, f"Error: {e}", ""


def pixel_to_normalized_box(x1, y1, x2, y2, img_width, img_height):
    """Convert pixel box [x1,y1,x2,y2] to normalized [cx,cy,w,h] format."""
    cx = ((x1 + x2) / 2) / img_width
    cy = ((y1 + y2) / 2) / img_height
    w = abs(x2 - x1) / img_width
    h = abs(y2 - y1) / img_height
    return [cx, cy, w, h]


def add_box_from_clicks(click_state, is_positive, evt: gr.SelectData):
    """Handle click on result image to define box corners."""
    if sam.last_image is None:
        return None, "⚠️ Segment an image first before adding boxes.", click_state

    # evt.index gives coordinates in the displayed image space
    # These should already be in original image coordinates for gr.Image
    x, y = evt.index[0], evt.index[1]

    # Clamp to image bounds
    img_w, img_h = sam.last_image.size
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))

    if click_state is None or click_state.get("first_click") is None:
        # First click - store it and show marker
        click_state = {"first_click": (x, y)}

        # Show first click marker on image
        img_with_marker = sam.last_image.copy()
        draw = ImageDraw.Draw(img_with_marker)
        # Draw crosshair at first click
        marker_size = 15
        draw.line([(x - marker_size, y), (x + marker_size, y)], fill=(255, 255, 0), width=3)
        draw.line([(x, y - marker_size), (x, y + marker_size)], fill=(255, 255, 0), width=3)
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 255, 0), width=2)

        # Also draw any existing pending boxes
        for (bx1, by1, bx2, by2, pos) in sam.pending_boxes:
            box_color = (0, 255, 0) if pos else (255, 0, 0)
            draw.rectangle([bx1, by1, bx2, by2], outline=box_color, width=4)

        mode = "INCLUDE (+)" if is_positive else "EXCLUDE (-)"
        return img_with_marker, f"First corner at ({int(x)}, {int(y)})\nMode: {mode}\n\nClick again to complete the box.", click_state
    else:
        # Second click - complete the box
        x1, y1 = click_state["first_click"]
        x2, y2 = x, y
        sam.add_pending_box(x1, y1, x2, y2, is_positive)
        click_state = {"first_click": None}

        # Re-render with all pending boxes
        img_with_boxes = sam.last_image.copy()
        draw = ImageDraw.Draw(img_with_boxes)
        for (bx1, by1, bx2, by2, pos) in sam.pending_boxes:
            box_color = (0, 255, 0) if pos else (255, 0, 0)
            draw.rectangle([bx1, by1, bx2, by2], outline=box_color, width=4)
            label = "+" if pos else "-"
            # Draw label with background for visibility
            draw.rectangle([bx1, by1, bx1 + 20, by1 + 20], fill=box_color)
            draw.text((bx1 + 6, by1 + 2), label, fill=(255, 255, 255))

        box_list = "\n".join([f"  {'[+] INCLUDE' if pos else '[-] EXCLUDE'} ({int(bx1)},{int(by1)}) → ({int(bx2)},{int(by2)})"
                              for (bx1, by1, bx2, by2, pos) in sam.pending_boxes])
        status = f"Pending boxes ({len(sam.pending_boxes)}):\n{box_list}\n\n→ Click 'Refine with Boxes' to apply"
        return img_with_boxes, status, click_state


def apply_box_refinement(confidence_threshold, show_boxes):
    """Apply pending boxes as geometric prompts and re-run inference."""
    if sam.last_state is None or sam.last_image is None:
        return None, "⚠️ Segment an image first before refining.", ""

    if not sam.pending_boxes:
        return None, "⚠️ No boxes to apply. Click on the result image to draw boxes.", ""

    try:
        import time
        t0 = time.time()

        state = sam.last_state
        img_width = sam.last_image.width
        img_height = sam.last_image.height

        # Count masks before refinement
        masks_before = 0
        if "masks" in state and state["masks"] is not None:
            masks_before = len(state["masks"])

        # Apply each pending box as a geometric prompt
        box_details = []
        for (x1, y1, x2, y2, is_positive) in sam.pending_boxes:
            norm_box = pixel_to_normalized_box(x1, y1, x2, y2, img_width, img_height)
            state = sam.processor.add_geometric_prompt(
                box=norm_box,
                label=is_positive,
                state=state
            )
            mode = "include" if is_positive else "exclude"
            box_details.append(f"  [{mode}] ({int(x1)},{int(y1)}) to ({int(x2)},{int(y2)})")

        # Update the saved state for future refinements
        sam.last_state = state

        refine_time = time.time() - t0
        print(f"Box refinement applied in {refine_time:.2f}s")

        # Clear pending boxes after applying
        applied_count = len(sam.pending_boxes)
        sam.clear_pending_boxes()

        # Render result
        final, mask_count = render_with_masks_and_boxes(
            sam.last_image, state, sam.last_prompts,
            confidence_threshold, show_boxes
        )

        # Detailed status
        status = f"Refined: {masks_before} → {mask_count} mask(s) | {refine_time:.2f}s\nApplied {applied_count} box(es):\n" + "\n".join(box_details)
        box_info = "Refinement complete. Draw more boxes to refine further."
        return final, status, box_info

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"Error during refinement: {e}", ""


def clear_boxes():
    """Clear all pending boxes."""
    sam.clear_pending_boxes()
    if sam.last_image is not None:
        return sam.last_image, "Pending boxes cleared.", ""
    return None, "No image loaded.", ""


# ============== BATCH PROCESSING ==============

def mask_to_rle(mask):
    """Convert binary mask to COCO RLE format."""
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if mask.ndim > 2:
        mask = mask.squeeze()
    # Ensure fortran order for pycocotools
    mask_fortran = np.asfortranarray(mask.astype(np.uint8))
    rle = mask_utils.encode(mask_fortran)
    # Convert bytes to string for JSON serialization
    rle['counts'] = rle['counts'].decode('utf-8')
    return rle


def batch_segment(files, prompt_text, confidence_threshold, export_formats, progress=gr.Progress()):
    """
    Process multiple images with given prompts and export results.

    Args:
        files: List of uploaded file objects
        prompt_text: Comma-separated prompts
        confidence_threshold: Min confidence for detections
        export_formats: List of export formats to generate
        progress: Gradio progress tracker

    Returns:
        results_df: DataFrame with results summary
        status: Status message
        output_zip_path: Path to downloadable zip file
    """
    import time
    import pandas as pd

    if not files:
        return None, "⚠️ No files uploaded", None

    prompts = parse_prompts(prompt_text)

    # Create temp output directory
    output_dir = tempfile.mkdtemp(prefix="sam3_batch_")

    # Create subdirectories for each export type
    export_dirs = {}
    if "JSON" in export_formats:
        export_dirs["json"] = os.path.join(output_dir, "json")
        os.makedirs(export_dirs["json"])
    if "PNG Masks" in export_formats:
        export_dirs["masks"] = os.path.join(output_dir, "masks")
        os.makedirs(export_dirs["masks"])
    if "Overlays" in export_formats:
        export_dirs["overlays"] = os.path.join(output_dir, "overlays")
        os.makedirs(export_dirs["overlays"])

    results = []
    total_time = 0

    # Process each image
    for i, file_obj in enumerate(progress.tqdm(files, desc="Processing images")):
        file_path = file_obj.name if hasattr(file_obj, 'name') else str(file_obj)
        image_name = Path(file_path).stem

        try:
            t0 = time.time()
            image = Image.open(file_path).convert('RGB')

            # Encode image once
            state = sam.processor.set_image(image)
            encode_time = time.time() - t0

            # Results for this image
            img_result = {
                "image": os.path.basename(file_path),
                "encode_time": f"{encode_time:.2f}s"
            }

            # Store all detections for export
            all_detections = []

            # Overlay image for visualization
            overlay_image = image.convert("RGBA")
            overlay_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay_layer)

            # Process each prompt
            for prompt_idx, prompt in enumerate(prompts):
                t1 = time.time()

                if prompt_idx > 0:
                    sam.processor.reset_all_prompts(state)

                output = sam.processor.set_text_prompt(state=state, prompt=prompt)
                infer_time = time.time() - t1

                masks = output.get("masks", [])
                boxes = output.get("boxes", None)
                scores = output.get("scores", None)

                if isinstance(masks, torch.Tensor):
                    masks = masks.cpu().numpy()
                if isinstance(boxes, torch.Tensor):
                    boxes = boxes.cpu().numpy()
                if isinstance(scores, torch.Tensor):
                    scores = scores.cpu().numpy()

                # Count detections above threshold
                prompt_count = 0
                color_rgb = COLORS[prompt_idx % len(COLORS)]
                color_rgba = (*color_rgb, 100)

                for j, mask in enumerate(masks):
                    score = scores[j] if scores is not None and j < len(scores) else 1.0

                    if score < confidence_threshold:
                        continue

                    if mask.ndim > 2:
                        mask = mask.squeeze()
                    if not np.any(mask > 0.5):
                        continue

                    prompt_count += 1

                    # Store detection for export
                    detection = {
                        "prompt": prompt,
                        "mask_idx": j,
                        "score": float(score),
                    }

                    if boxes is not None and j < len(boxes):
                        detection["box"] = boxes[j].tolist()

                    # Add RLE if JSON export is selected
                    if "JSON" in export_formats:
                        detection["rle"] = mask_to_rle(mask > 0.5)

                    all_detections.append(detection)

                    # Draw on overlay
                    mask_u8 = (mask > 0.5).astype(np.uint8) * 255
                    color_layer = Image.new("RGBA", image.size, color_rgba)
                    overlay_layer.paste(color_layer, (0, 0), Image.fromarray(mask_u8, "L"))

                    if boxes is not None and j < len(boxes):
                        box = boxes[j]
                        overlay_draw.rectangle(
                            [box[0], box[1], box[2], box[3]],
                            outline=(*color_rgb, 255),
                            width=3
                        )

                    # Save individual mask PNG
                    if "PNG Masks" in export_formats:
                        mask_filename = f"{image_name}_{prompt}_{j}.png"
                        mask_image = Image.fromarray(mask_u8, "L")
                        mask_image.save(os.path.join(export_dirs["masks"], mask_filename))

                img_result[prompt] = prompt_count

            # Save JSON detections
            if "JSON" in export_formats:
                json_path = os.path.join(export_dirs["json"], f"{image_name}.json")
                with open(json_path, 'w') as f:
                    json.dump({
                        "image": os.path.basename(file_path),
                        "width": image.width,
                        "height": image.height,
                        "prompts": prompts,
                        "confidence_threshold": confidence_threshold,
                        "detections": all_detections
                    }, f, indent=2)

            # Save overlay image
            if "Overlays" in export_formats:
                final_overlay = Image.alpha_composite(overlay_image, overlay_layer).convert("RGB")
                overlay_path = os.path.join(export_dirs["overlays"], f"{image_name}_overlay.png")
                final_overlay.save(overlay_path)

            proc_time = time.time() - t0
            total_time += proc_time
            img_result["total_time"] = f"{proc_time:.2f}s"
            results.append(img_result)

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "image": os.path.basename(file_path),
                "error": str(e)
            })

    # Create results DataFrame
    df = pd.DataFrame(results)

    # Save CSV summary
    csv_path = os.path.join(output_dir, "batch_results.csv")
    df.to_csv(csv_path, index=False)

    # Create zip file for download
    zip_path = os.path.join(tempfile.gettempdir(), f"sam3_batch_{int(time.time())}.zip")
    shutil.make_archive(zip_path.replace('.zip', ''), 'zip', output_dir)

    # Status message
    status = f"✅ Processed {len(files)} images in {total_time:.1f}s\n"
    status += f"Exports: {', '.join(export_formats)}\n"
    status += f"Output directory: {output_dir}"

    return df, status, zip_path


def get_batch_preview(files):
    """Show preview of uploaded files."""
    if not files:
        return "No files uploaded"

    file_list = []
    for f in files[:10]:  # Show first 10
        name = os.path.basename(f.name if hasattr(f, 'name') else str(f))
        file_list.append(f"  • {name}")

    if len(files) > 10:
        file_list.append(f"  ... and {len(files) - 10} more")

    return f"**{len(files)} files selected:**\n" + "\n".join(file_list)


# UI
with gr.Blocks() as demo:
    gr.Markdown("# SAM 3 Object Segmenter")

    # State for click tracking
    click_state = gr.State({"first_click": None})

    with gr.Tab("Upload Image"):
        with gr.Row():
            with gr.Column(scale=1):
                in_up = gr.Image(type="pil", label="Upload Image", height=300)
                txt_up = gr.Textbox(
                    label="Prompts (comma-separated)",
                    value="person, car, backpack",
                    placeholder="e.g., person, dog, bicycle"
                )
                with gr.Row():
                    conf_up = gr.Slider(
                        minimum=0.1, maximum=0.9, step=0.05, value=0.5,
                        label="Confidence Threshold"
                    )
                    box_up = gr.Checkbox(value=True, label="Show Bounding Boxes")
                btn_up = gr.Button("Segment", variant="primary")
            with gr.Column(scale=1):
                out_up = gr.Image(label="Result (click to draw boxes)", height=300, interactive=False)
                stat_up = gr.Textbox(label="Results", lines=4)

        # Box Refinement Section
        with gr.Accordion("🔲 Interactive Box Refinement", open=True):
            gr.Markdown("""
            **How to use:** After segmenting, click twice on the result image to draw a box.
            - **Green (+)**: Include this region in segmentation
            - **Red (-)**: Exclude this region from segmentation
            """)
            with gr.Row():
                box_mode_up = gr.Radio(
                    choices=["Include (+)", "Exclude (-)"],
                    value="Include (+)",
                    label="Box Mode",
                    scale=2
                )
                btn_refine_up = gr.Button("Refine with Boxes", variant="primary", scale=1)
                btn_clear_up = gr.Button("Clear Boxes", scale=1)
            box_info_up = gr.Textbox(label="Box Status", lines=3, interactive=False)

        # Wire up Upload tab
        btn_up.click(
            segment_image,
            [in_up, txt_up, conf_up, box_up],
            [out_up, stat_up, box_info_up]
        )

        # Click handler for drawing boxes
        def handle_click_up(click_st, box_mode, evt: gr.SelectData):
            is_positive = box_mode == "Include (+)"
            return add_box_from_clicks(click_st, is_positive, evt)

        out_up.select(
            handle_click_up,
            [click_state, box_mode_up],
            [out_up, box_info_up, click_state]
        )

        btn_refine_up.click(
            apply_box_refinement,
            [conf_up, box_up],
            [out_up, stat_up, box_info_up]
        )

        btn_clear_up.click(
            clear_boxes,
            [],
            [out_up, box_info_up, stat_up]
        )

    with gr.Tab("Webcam"):
        gr.Markdown("**Instructions:** Click 📷 to capture a frame, then click **Segment**.")
        with gr.Row():
            with gr.Column(scale=1):
                in_cam = gr.Image(
                    sources=["webcam"],
                    type="pil",
                    label="Webcam",
                    height=300,
                )
                txt_cam = gr.Textbox(
                    label="Prompts (comma-separated)",
                    value="person",
                    placeholder="e.g., person, dog, bicycle"
                )
                with gr.Row():
                    conf_cam = gr.Slider(
                        minimum=0.1, maximum=0.9, step=0.05, value=0.5,
                        label="Confidence Threshold"
                    )
                    box_cam = gr.Checkbox(value=True, label="Show Bounding Boxes")
                btn_cam = gr.Button("Segment", variant="primary")
            with gr.Column(scale=1):
                out_cam = gr.Image(label="Result (click to draw boxes)", height=300, interactive=False)
                stat_cam = gr.Textbox(label="Results", lines=4)

        # Box Refinement Section for Webcam
        with gr.Accordion("🔲 Interactive Box Refinement", open=True):
            gr.Markdown("""
            **How to use:** After segmenting, click twice on the result image to draw a box.
            - **Green (+)**: Include this region in segmentation
            - **Red (-)**: Exclude this region from segmentation
            """)
            with gr.Row():
                box_mode_cam = gr.Radio(
                    choices=["Include (+)", "Exclude (-)"],
                    value="Include (+)",
                    label="Box Mode",
                    scale=2
                )
                btn_refine_cam = gr.Button("Refine with Boxes", variant="primary", scale=1)
                btn_clear_cam = gr.Button("Clear Boxes", scale=1)
            box_info_cam = gr.Textbox(label="Box Status", lines=3, interactive=False)

        # Wire up Webcam tab
        btn_cam.click(
            segment_image,
            [in_cam, txt_cam, conf_cam, box_cam],
            [out_cam, stat_cam, box_info_cam]
        )

        # Click handler for drawing boxes
        def handle_click_cam(click_st, box_mode, evt: gr.SelectData):
            is_positive = box_mode == "Include (+)"
            return add_box_from_clicks(click_st, is_positive, evt)

        out_cam.select(
            handle_click_cam,
            [click_state, box_mode_cam],
            [out_cam, box_info_cam, click_state]
        )

        btn_refine_cam.click(
            apply_box_refinement,
            [conf_cam, box_cam],
            [out_cam, stat_cam, box_info_cam]
        )

        btn_clear_cam.click(
            clear_boxes,
            [],
            [out_cam, box_info_cam, stat_cam]
        )

    # ============== BATCH PROCESSING TAB ==============
    with gr.Tab("Batch Processing"):
        gr.Markdown("""
        ### Process Multiple Images
        Upload multiple images and segment them all with the same prompts.
        Export results as JSON (with RLE masks), PNG masks, or overlay images.
        """)

        with gr.Row():
            with gr.Column(scale=1):
                batch_files = gr.Files(
                    label="Upload Images",
                    file_count="multiple",
                    file_types=["image"]
                )
                batch_preview = gr.Markdown("No files uploaded")

                batch_prompts = gr.Textbox(
                    label="Prompts (comma-separated)",
                    value="person, car",
                    placeholder="e.g., person, dog, bicycle"
                )

                with gr.Row():
                    batch_conf = gr.Slider(
                        minimum=0.1, maximum=0.9, step=0.05, value=0.5,
                        label="Confidence Threshold"
                    )

                batch_formats = gr.CheckboxGroup(
                    choices=["JSON", "PNG Masks", "Overlays"],
                    value=["JSON", "Overlays"],
                    label="Export Formats"
                )

                batch_btn = gr.Button("Process Batch", variant="primary")

            with gr.Column(scale=1):
                batch_status = gr.Textbox(label="Status", lines=4, interactive=False)
                batch_results = gr.Dataframe(
                    label="Results Summary",
                    interactive=False,
                    wrap=True
                )
                batch_download = gr.File(label="Download Results (ZIP)", interactive=False)

        # Wire up file preview
        batch_files.change(
            get_batch_preview,
            [batch_files],
            [batch_preview]
        )

        # Wire up batch processing
        batch_btn.click(
            batch_segment,
            [batch_files, batch_prompts, batch_conf, batch_formats],
            [batch_results, batch_status, batch_download]
        )

    # ============== VIDEO PROCESSING TAB ==============
    with gr.Tab("Video Processing"):
        gr.Markdown("""
        ### Video Object Tracking
        Upload a video or record from webcam, then track objects through frames using text prompts.
        The model will propagate your prompt across all frames.

        **Note:** Video model loads on first use (~4GB, may take a moment).
        """)

        # Video state
        video_state = gr.State({
            "loaded": False,
            "current_frame": 0,
            "total_frames": 0,
            "tracked": False
        })

        with gr.Row():
            with gr.Column(scale=1):
                # Input source tabs
                with gr.Tabs():
                    with gr.Tab("Upload Video"):
                        video_input = gr.File(
                            label="Upload Video",
                            file_types=["video"],
                            file_count="single"
                        )
                        video_load_btn = gr.Button("Load Video", variant="secondary")

                    with gr.Tab("Record from Webcam"):
                        gr.Markdown("""
                        **Instructions:** Click the record button to capture video from your webcam.
                        Recording will automatically stop after the clip is captured.
                        """)
                        webcam_video = gr.Video(
                            label="Webcam Recording",
                            sources=["webcam"],
                            include_audio=False,
                        )
                        webcam_load_btn = gr.Button("Load Recording", variant="secondary")

                video_prompt = gr.Textbox(
                    label="Text Prompt",
                    value="person",
                    placeholder="What to track? e.g., person, dog, car"
                )

                video_frame_slider = gr.Slider(
                    minimum=0,
                    maximum=100,
                    step=1,
                    value=0,
                    label="Annotation Frame",
                    info="Select frame to add prompt"
                )

                video_direction = gr.Radio(
                    choices=["both", "forward", "backward"],
                    value="both",
                    label="Propagation Direction"
                )

                with gr.Row():
                    video_add_prompt_btn = gr.Button("Add Prompt", variant="secondary")
                    video_track_btn = gr.Button("Track", variant="primary")

                with gr.Row():
                    video_export_btn = gr.Button("Export Video", variant="secondary")
                    video_reset_btn = gr.Button("Reset Session", variant="stop")

            with gr.Column(scale=1):
                video_preview = gr.Image(label="Frame Preview", height=400)
                video_status = gr.Textbox(label="Status", lines=4, interactive=False)
                video_playback_slider = gr.Slider(
                    minimum=0,
                    maximum=100,
                    step=1,
                    value=0,
                    label="Playback (after tracking)"
                )
                video_download = gr.File(label="Download Tracked Video", interactive=False)

        # ===== Video Handler Functions =====

        def load_video(video_file, state):
            """Load video and start session."""
            if video_file is None:
                return None, "⚠️ Please upload a video first", state, gr.update()

            try:
                video_path = video_file.name if hasattr(video_file, 'name') else str(video_file)

                # Start session (this also extracts frames)
                video_app.start_session(video_path)

                # Update state
                state["loaded"] = True
                state["current_frame"] = 0
                state["total_frames"] = video_app.total_frames
                state["tracked"] = False

                # Get first frame
                first_frame = video_app.frames[0] if video_app.frames else None

                status = f"✅ Video loaded: {video_app.total_frames} frames @ {video_app.fps:.1f} fps\n"
                status += f"Session: {video_app.active_session_id[:8]}...\n"
                status += "Select a frame and add a text prompt to begin tracking."

                return (
                    first_frame,
                    status,
                    state,
                    gr.update(maximum=max(0, video_app.total_frames - 1), value=0)
                )

            except Exception as e:
                import traceback
                traceback.print_exc()
                return None, f"❌ Error loading video: {e}", state, gr.update()

        def update_frame_preview(frame_idx, state):
            """Update preview when slider changes."""
            print(f"[DEBUG] update_frame_preview: frame_idx={frame_idx}, frames_count={len(video_app.frames)}")

            # Check video_app directly since state may not sync properly
            if not video_app.frames:
                print("[DEBUG] No frames available")
                return None

            frame_idx = int(frame_idx)
            if frame_idx < 0 or frame_idx >= len(video_app.frames):
                print(f"[DEBUG] Invalid frame index: {frame_idx}")
                return None

            # If tracked, show overlay; otherwise show raw frame
            if video_app.frame_masks and frame_idx in video_app.frame_masks:
                result = video_app.get_frame_with_overlay(frame_idx)
                print(f"[DEBUG] Returning overlay frame: {type(result)}")
                return result
            else:
                result = video_app.frames[frame_idx]
                print(f"[DEBUG] Returning raw frame: {type(result)}, size={result.size if result else None}")
                return result

        def add_video_prompt(prompt, frame_idx, state):
            """Add text prompt to specific frame."""
            if not video_app.active_session_id:
                return None, "⚠️ Load a video first", state

            if not prompt.strip():
                return None, "⚠️ Enter a text prompt", state

            try:
                frame_idx = int(frame_idx)
                result = video_app.add_text_prompt(frame_idx, prompt.strip())

                # Show frame preview
                frame = video_app.frames[frame_idx] if frame_idx < len(video_app.frames) else None

                state["loaded"] = True  # Ensure state is synced
                status = f"✅ Added prompt '{prompt}' on frame {frame_idx}\n"
                status += f"Objects tracked: {len(video_app.tracked_objects)}\n"
                status += "Click 'Track' to propagate through video."

                return frame, status, state

            except Exception as e:
                import traceback
                traceback.print_exc()
                return None, f"❌ Error adding prompt: {e}", state

        def track_video(direction, state, progress=gr.Progress()):
            """Propagate prompts through video."""
            if not video_app.active_session_id:
                return None, "⚠️ Load a video first", state, gr.update()

            if not video_app.tracked_objects:
                return None, "⚠️ Add a prompt first", state, gr.update()

            try:
                status_lines = [f"Tracking with direction: {direction}..."]

                # Progress callback
                def update_progress(frame_idx, total):
                    progress((frame_idx + 1) / total, desc=f"Frame {frame_idx + 1}/{total}")

                # Run propagation
                results = video_app.propagate(direction=direction, progress_callback=update_progress)

                state["tracked"] = True

                # Get first tracked frame
                first_tracked = video_app.get_frame_with_overlay(0)

                status = f"✅ Tracking complete!\n"
                status += f"Frames processed: {len(results)}\n"
                status += f"Objects tracked: {len(video_app.tracked_objects)}\n"
                for obj_id, info in video_app.tracked_objects.items():
                    status += f"  • {info['prompt']}\n"
                status += "\nUse playback slider to view results, or export video."

                return (
                    first_tracked,
                    status,
                    state,
                    gr.update(maximum=max(0, video_app.total_frames - 1), value=0)
                )

            except Exception as e:
                import traceback
                traceback.print_exc()
                return None, f"❌ Error during tracking: {e}", state, gr.update()

        def playback_frame(frame_idx, state):
            """Show tracked frame during playback."""
            if not video_app.frame_masks:
                return None

            frame_idx = int(frame_idx)
            return video_app.get_frame_with_overlay(frame_idx)

        def export_tracked_video(state):
            """Export video with tracking overlays."""
            if not state.get("tracked"):
                return None, "⚠️ Track video first before exporting"

            try:
                output_path = os.path.join(
                    tempfile.gettempdir(),
                    f"sam3_tracked_{int(time.time())}.mp4"
                )
                video_app.export_video(output_path)
                return output_path, f"✅ Video exported to: {output_path}"

            except Exception as e:
                import traceback
                traceback.print_exc()
                return None, f"❌ Error exporting: {e}"

        def reset_video_session(state):
            """Reset the video session."""
            video_app.close_session()
            video_app.frames = []
            video_app.frame_masks = {}
            video_app.tracked_objects = {}

            state["loaded"] = False
            state["tracked"] = False
            state["current_frame"] = 0
            state["total_frames"] = 0

            return None, "Session reset. Upload a new video to begin.", state

        def load_webcam_recording(webcam_video, state):
            """Load video from webcam recording."""
            if webcam_video is None:
                return None, "⚠️ Please record a video first using the webcam", state, gr.update()

            try:
                # webcam_video is the path to the recorded video file
                video_path = webcam_video if isinstance(webcam_video, str) else str(webcam_video)

                # Start session (this also extracts frames)
                video_app.start_session(video_path)

                # Update state
                state["loaded"] = True
                state["current_frame"] = 0
                state["total_frames"] = video_app.total_frames
                state["tracked"] = False

                # Get first frame
                first_frame = video_app.frames[0] if video_app.frames else None

                status = f"✅ Webcam recording loaded: {video_app.total_frames} frames @ {video_app.fps:.1f} fps\n"
                status += f"Session: {video_app.active_session_id[:8]}...\n"
                status += "Select a frame and add a text prompt to begin tracking."

                return (
                    first_frame,
                    status,
                    state,
                    gr.update(maximum=max(0, video_app.total_frames - 1), value=0)
                )

            except Exception as e:
                import traceback
                traceback.print_exc()
                return None, f"❌ Error loading webcam recording: {e}", state, gr.update()

        # Wire up video handlers
        video_load_btn.click(
            load_video,
            [video_input, video_state],
            [video_preview, video_status, video_state, video_frame_slider]
        )

        # Wire up webcam recording handler
        webcam_load_btn.click(
            load_webcam_recording,
            [webcam_video, video_state],
            [video_preview, video_status, video_state, video_frame_slider]
        )

        video_frame_slider.change(
            update_frame_preview,
            [video_frame_slider, video_state],
            [video_preview]
        )

        video_add_prompt_btn.click(
            add_video_prompt,
            [video_prompt, video_frame_slider, video_state],
            [video_preview, video_status, video_state]
        )

        video_track_btn.click(
            track_video,
            [video_direction, video_state],
            [video_preview, video_status, video_state, video_playback_slider]
        )

        video_playback_slider.change(
            playback_frame,
            [video_playback_slider, video_state],
            [video_preview]
        )

        video_export_btn.click(
            export_tracked_video,
            [video_state],
            [video_download, video_status]
        )

        video_reset_btn.click(
            reset_video_session,
            [video_state],
            [video_preview, video_status, video_state]
        )

if __name__ == "__main__":
    print("Starting Gradio Server on port 7861...")
    demo.launch(server_name="0.0.0.0", server_port=7861)
