import json
import sys
from pathlib import Path
import torch

repo = Path("/workspace/DDP")
sys.path.insert(0, str(repo))

from tests.eval_paper42_rd import create_dpp_yuv
from dpp.models.preprocessor import DPPPreprocessor

ckpt = torch.load(repo / "artifacts/openbook_multi4_rawyuv_qid_g0_l0005_100.pt", map_location="cpu")
pre = DPPPreprocessor(
    residual_mode=bool(ckpt.get("residual_mode", True)),
    residual_strength=float(ckpt.get("residual_strength", 1.0)),
)
pre.load_state_dict(ckpt["preprocessor"], strict=True)
pre.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pre = pre.to(device)
manifest = json.loads((repo / "artifacts/openbook_overfit_multi4_yuv_manifest.json").read_text())
out_dir = repo / "artifacts/openbook_identity_probe_rawyuv_qid100"
out_dir.mkdir(parents=True, exist_ok=True)
summary = {}
for seq in manifest["sequences"]:
    name = seq["name"]
    src = Path(seq["path"])
    w = int(seq["width"])
    h = int(seq["height"])
    num_frames = 20
    dpp = out_dir / f"{name}_qid100_dpp.yuv"
    create_dpp_yuv(src, dpp, w, h, num_frames, pre, device, yuv_limited_range=bool(manifest.get("yuv_limited_range", True)))
    frame_bytes = w * h * 3 // 2
    nbytes = frame_bytes * num_frames
    a = src.read_bytes()[:nbytes]
    b = dpp.read_bytes()[:nbytes]
    diff = sum(int(x != y) for x, y in zip(a, b))
    summary[name] = {
        "src_yuv": str(src),
        "dpp_yuv": str(dpp),
        "same_bytes_first_20_frames": bool(a == b),
        "diff_bytes": int(diff),
    }
summary_path = out_dir / "identity_probe_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(summary_path)
print(json.dumps(summary, indent=2))
