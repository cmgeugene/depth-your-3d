"""Server settings. Every value can be overridden with a DS_* environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
DATA_DIR = Path(os.environ.get("DS_DATA_DIR", ROOT / "data")).resolve()
MEDIA_DIR = DATA_DIR / "media"
JOBS_DIR = DATA_DIR / "jobs"

HOST = os.environ.get("DS_HOST", "0.0.0.0")
PORT = int(os.environ.get("DS_PORT", "8000"))

# Uploaded media and finished jobs are deleted after this many hours.
TTL_HOURS = float(os.environ.get("DS_TTL_HOURS", "24"))
MAX_UPLOAD_MB = int(os.environ.get("DS_MAX_UPLOAD_MB", "4096"))

# Frames per forward pass. 8 is comfortable for Large at 518px on a 24GB card.
BATCH_SIZE = int(os.environ.get("DS_BATCH", "8"))
DEFAULT_MODEL = os.environ.get("DS_DEFAULT_MODEL", "vda_small")

# Jobs without depth output (stepped video from the editor) skip the GPU queue and run
# on this many CPU workers alongside it.
CPU_WORKERS = int(os.environ.get("DS_CPU_WORKERS", "2"))

# The timing editor preloads one JPEG per frame, so very long clips are refused.
MAX_EDITOR_FRAMES = int(os.environ.get("DS_MAX_EDITOR_FRAMES", "3000"))
PREVIEW_WIDTH = int(os.environ.get("DS_PREVIEW_WIDTH", "480"))
THUMB_WIDTH = 120

# Shot-cut detection defaults (scdet score, 0-100).
CUT_THRESHOLD = float(os.environ.get("DS_CUT_THRESHOLD", "12"))
CUT_MIN_SHOT = int(os.environ.get("DS_CUT_MIN_SHOT", "6"))

# Upscale engines (Real-ESRGAN, RIFE) installed by setup-upscale-engines.bat. Keep the path ASCII:
# older ncnn Windows builds cannot open model files under non-ASCII paths.
UPSCALE_ENGINES_DIR = Path(os.environ.get("DS_UPSCALE_ENGINES", ROOT / "engines")).resolve()
# Longest side of an upscaled output. The PNG frame cache grows with the square of this.
UPSCALE_MAX_SIDE = int(os.environ.get("DS_UPSCALE_MAX_SIDE", "8192"))

# Image cleanup (FLUX.1 [dev] low-denoise img2img). The repo supplies text encoders, VAE and scheduler
# (gated: accept the license on Hugging Face first); the transformer is Nunchaku's INT4 build.
FLUX_REPO = os.environ.get("DS_FLUX_REPO", "black-forest-labs/FLUX.1-dev")
FLUX_TRANSFORMER = os.environ.get("DS_FLUX_TRANSFORMER", "")  # empty: Nunchaku INT4/FP4 matching the GPU
# auto: stream the transformer from system RAM on cards under 16GB; on/off to force it.
FLUX_OFFLOAD = os.environ.get("DS_FLUX_OFFLOAD", "auto")
# Minutes without cleanup jobs before Flux leaves VRAM (0 keeps it loaded).
FLUX_IDLE_MIN = float(os.environ.get("DS_FLUX_IDLE_MIN", "10"))
FLUX_CACHE_DIR = DATA_DIR / "flux-prompts"  # cached T5/CLIP embeddings, a few MB per prompt
CLEANUP_MAX_MP = float(os.environ.get("DS_CLEANUP_MAX_MP", "12"))  # largest image in megapixels
# Above this size the VAE encodes/decodes in 1024px tiles: at 6.3MP the whole-image VAE pass alone took
# most of a 24GB card, tiled it peaks near 2.6GB. Tiles differ from the whole-image pass by ~0.6/255 on
# average (PSNR ~50dB), well under the VAE round trip's own loss. Offload mode always tiles.
CLEANUP_TILE_MP = float(os.environ.get("DS_CLEANUP_TILE_MP", "4.2"))
# Flux itself samples images above this size in overlapping tiles. It was trained up to about 2MP; a 6.3MP
# image sampled in one pass came out with a visible 16px patch grid on flat areas (ceilings, walls), while
# a 2MP crop of it with the same settings and seed stayed clean.
CLEANUP_SAMPLE_MP = float(os.environ.get("DS_CLEANUP_SAMPLE_MP", "2.0"))
# Auto-select on the cleanup page: SAM 3.1 in its own environment (it needs numpy<2), e.g. another
# project's .venv. Empty paths turn the feature off. The worker exits after DS_SAM3_IDLE_SEC idle seconds.
SAM3_PYTHON = os.environ.get("DS_SAM3_PYTHON", "")
SAM3_CHECKPOINT = os.environ.get("DS_SAM3_CHECKPOINT", "")
SAM3_IDLE_SEC = float(os.environ.get("DS_SAM3_IDLE_SEC", "120"))
# Clay reference videos: SAM 3D Body in its own environment (Python 3.11 + its repository checkout).
# Empty paths turn the tool off. The worker keeps its models loaded between jobs and exits after
# DS_CLAY_IDLE_SEC idle seconds to give the VRAM back.
CLAY_PYTHON = os.environ.get("DS_CLAY_PYTHON", "")
CLAY_REPO = os.environ.get("DS_CLAY_REPO", "")
CLAY_CHECKPOINT = os.environ.get("DS_CLAY_CHECKPOINT", "")  # empty: facebook/sam-3d-body-dinov3 (gated)
CLAY_IDLE_SEC = float(os.environ.get("DS_CLAY_IDLE_SEC", "300"))
# Clay over a depth video: Gaussian sigma (frames) of the depth video's person depth that steadies the
# figures' depth (0 = off, SAM's depth only).
CLAY_DEPTH_GUIDE = float(os.environ.get("DS_CLAY_DEPTH_GUIDE", "4"))
# MoGe-2 field of view from this many frames per shot (0 = every frame). Only the shot median is used,
# and running it on every frame took 20-30 % of a clay job.
CLAY_FOV_SAMPLES = int(os.environ.get("DS_CLAY_FOV_SAMPLES", "5"))
CLAY_MAX_FRAMES = int(os.environ.get("DS_CLAY_MAX_FRAMES", "3000"))  # meshes of every frame are held in RAM

FFMPEG = os.environ.get("DS_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("DS_FFPROBE", "ffprobe")

MODELS = {
    "small": {
        "repo": "depth-anything/Depth-Anything-V2-Small-hf",
        "label": "이미지 Small (25M)",
        "license": "Apache-2.0",
    },
    "base": {
        "repo": "depth-anything/Depth-Anything-V2-Base-hf",
        "label": "이미지 Base (98M)",
        "license": "CC-BY-NC-4.0",
    },
    "large": {
        "repo": "depth-anything/Depth-Anything-V2-Large-hf",
        "label": "이미지 Large (335M)",
        "license": "CC-BY-NC-4.0",
    },
    # Video Depth Anything: looks at neighbouring frames, so surfaces do not wobble over time.
    # Code is vendored in server/vda (wrapper: server/video_depth.py); weights come from these repos.
    # Small runs offline or streaming, chosen per job (DepthParams.vda_mode). Large is streaming only:
    # offline Large can need more than the 24GB the server has. "modes" lists what a model allows.
    "vda_small": {
        "vda": {"repo": "depth-anything/Video-Depth-Anything-Small", "file": "video_depth_anything_vits.pth",
                "encoder": "vits"},
        "label": "Video Small (28M, 영상용)",
        "license": "Apache-2.0",
        "modes": ["offline", "stream"],
    },
    "vda_large": {
        "vda": {"repo": "depth-anything/Video-Depth-Anything-Large", "file": "video_depth_anything_vitl.pth",
                "encoder": "vitl"},
        "label": "Video Large (382M, 영상용)",
        "license": "CC-BY-NC-4.0",
        "modes": ["stream"],
    },
}
ENABLED_MODELS = [
    m.strip() for m in os.environ.get("DS_MODELS", "vda_small,vda_large,small,base,large").split(",")
    if m.strip() in MODELS
]
VDA_MODES = {"offline": "오프라인", "stream": "스트리밍"}
INPUT_SIZES = [518, 644, 756, 1036]
# Video models, offline mode: the whole clip is inferred in one pass (cuts only steer brightness
# normalization), so a wrongly detected cut does not break the depth. Every drawing is held in RAM at
# working size (~1.8MB at 518px for 21:9), so longer clips fall back to one pass per cut.
VDA_ONEPASS_MAX_FRAMES = int(os.environ.get("DS_VDA_ONEPASS_FRAMES", "1500"))
