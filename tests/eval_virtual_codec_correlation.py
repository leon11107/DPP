from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dpp.virtual_codec.codec import VirtualCodec


@dataclass(slots=True)
class PreparedItem:
    index: int
    group: str
    source_path: str
    image_path: Path
    reference_path: Path


def _build_logger(log_path: Path | None, quiet: bool) -> Callable[[str], None]:
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n=== correlation eval start {datetime.now().isoformat(timespec='seconds')} ===\n")

    def _log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        if not quiet:
            print(line, flush=True)
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    return _log


def _run(cmd: list[str]) -> None:
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n"
            f"stderr:\n{result.stderr.strip()}"
        )


def _run_capture(cmd: list[str]) -> str:
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n"
            f"stderr:\n{result.stderr.strip()}"
        )
    return result.stdout


def _list_source_images(source_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    files = [p for p in sorted(source_dir.rglob("*")) if p.is_file() and p.suffix.lower() in exts]
    return files


def _resolve_inter_reference_path(src: Path, source_dir: Path) -> Path | None:
    if src.name == "im2.png":
        direct = src.with_name("im1.png")
        if direct.exists():
            return direct

    stem_match = re.match(r"(?P<idx>\d+)_im2$", src.stem)
    if stem_match is not None:
        list_path = source_dir.parent / f"{source_dir.name}_list.txt"
        if list_path.exists():
            idx = int(stem_match.group("idx"))
            lines = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if 0 <= idx < len(lines):
                original_im2 = Path(lines[idx])
                if not original_im2.is_absolute():
                    candidate_paths = [
                        (REPO_ROOT / original_im2).resolve(),
                        (list_path.parent / original_im2).resolve(),
                    ]
                    original_im2 = next((p for p in candidate_paths if p.exists()), candidate_paths[0])
                reference = original_im2.with_name("im1.png")
                if reference.exists():
                    return reference

    prefix_match = re.match(r"(?P<prefix>.+)_im2$", src.stem)
    if prefix_match is not None:
        sibling = src.with_name(f"{prefix_match.group('prefix')}_im1{src.suffix}")
        if sibling.exists():
            return sibling

    return None


def _load_gray_pil(path: Path, resize: tuple[int, int] | None = None) -> Image.Image:
    img = Image.open(path).convert("L")
    if resize is not None:
        img = img.resize(resize, Image.BICUBIC)
    return img


def _add_gaussian_noise(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    noisy = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32), 0.0, 1.0)
    noisy_u8 = (noisy * 255.0).round().astype(np.uint8)
    return Image.fromarray(noisy_u8, mode="L")


def prepare_abc_images(
    *,
    source_dir: Path,
    out_dir: Path,
    num_per_group: int,
    blur_radius: float,
    noise_sigma: float,
    seed: int,
    resize: tuple[int, int] | None,
    vc_mode: str,
    log: Callable[[str], None],
) -> list[PreparedItem]:
    src_files = _list_source_images(source_dir)
    if len(src_files) < num_per_group:
        raise RuntimeError(
            f"not enough source images in {source_dir}; need {num_per_group}, got {len(src_files)}"
        )

    rng = random.Random(seed)
    selected = rng.sample(src_files, num_per_group)
    np_rng = np.random.default_rng(seed + 17)

    a_dir = out_dir / "A_clear"
    b_dir = out_dir / "B_blur"
    c_dir = out_dir / "C_noise"
    ref_dir = out_dir / "refs"
    a_dir.mkdir(parents=True, exist_ok=True)
    b_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    items: list[PreparedItem] = []
    idx = 0
    for i, src in enumerate(selected):
        base = f"{i:04d}_{src.stem}.png"
        clear = _load_gray_pil(src, resize=resize)
        blur = clear.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        noise = _add_gaussian_noise(clear, sigma=noise_sigma, rng=np_rng)

        clear_path = a_dir / base
        blur_path = b_dir / base
        noise_path = c_dir / base
        clear.save(clear_path)
        blur.save(blur_path)
        noise.save(noise_path)

        if vc_mode == "inter":
            reference_src = _resolve_inter_reference_path(src, source_dir)
            if reference_src is None:
                raise RuntimeError(
                    f"failed to resolve inter reference for {src}; "
                    "provide Vimeo triplet im2 sources or a source list mapping"
                )
            reference_img = _load_gray_pil(reference_src, resize=resize)
            reference_path = ref_dir / base
            reference_img.save(reference_path)
        else:
            reference_path = clear_path

        items.append(
            PreparedItem(
                index=idx,
                group="A_clear",
                source_path=str(src),
                image_path=clear_path,
                reference_path=reference_path,
            )
        )
        idx += 1
        items.append(
            PreparedItem(
                index=idx,
                group="B_blur",
                source_path=str(src),
                image_path=blur_path,
                reference_path=reference_path,
            )
        )
        idx += 1
        items.append(
            PreparedItem(
                index=idx,
                group="C_noise",
                source_path=str(src),
                image_path=noise_path,
                reference_path=reference_path,
            )
        )
        idx += 1

    log(
        f"prepared images: {len(items)} total "
        f"(A/B/C each {num_per_group}) at {out_dir}"
    )
    return items


def _load_image_tensor(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # [1, H, W]


def _resolve_ffprobe(ffmpeg_bin: str) -> str:
    ffmpeg_path = Path(ffmpeg_bin)
    sibling = ffmpeg_path.with_name("ffprobe")
    if sibling.exists():
        return str(sibling)
    return shutil.which("ffprobe") or "ffprobe"


def _encoded_frame_shape(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        width, height = img.size
    # Match ffmpeg scale=trunc(iw/2)*2:trunc(ih/2)*2 before libx264.
    return max(2, (width // 2) * 2), max(2, (height // 2) * 2)


def _load_codec_from_checkpoint(codec: VirtualCodec, checkpoint: Path, log: Callable[[str], None]) -> None:
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "codec" in state:
        codec.load_state_dict(state["codec"], strict=False)
        log(f"loaded codec weights from {checkpoint} (key=codec)")
        return
    if isinstance(state, dict) and "entropy" in state:
        codec.entropy.load_state_dict(state["entropy"], strict=False)
        log(f"loaded entropy weights from {checkpoint} (key=entropy)")
        return
    if isinstance(state, dict):
        try:
            codec.load_state_dict(state, strict=False)
            log(f"loaded codec state_dict from {checkpoint} (direct dict)")
            return
        except Exception as exc:
            raise RuntimeError(f"unsupported checkpoint format: {checkpoint}\n{exc}") from exc
    raise RuntimeError(f"unsupported checkpoint payload type: {type(state)}")


def warmup_entropy_only(
    *,
    codec: VirtualCodec,
    images: torch.Tensor,
    references: torch.Tensor,
    qp: int,
    steps: int,
    batch_size: int,
    lr: float,
    log_every: int,
    seed: int,
    device: torch.device,
    vc_mode: str,
    log: Callable[[str], None],
) -> list[dict[str, float]]:
    if steps <= 0:
        log("warmup skipped because steps <= 0")
        return []

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    for p in codec.parameters():
        p.requires_grad = False
    for p in codec.entropy.parameters():
        p.requires_grad = True

    codec.eval()
    codec.entropy.train()
    optimizer = torch.optim.Adam(codec.entropy.parameters(), lr=lr)

    dataset = TensorDataset(images, references)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    iterator = iter(loader)

    history: list[dict[str, float]] = []
    start = time.perf_counter()
    log(
        f"entropy warmup start: steps={steps}, lr={lr}, batch_size={batch_size}, "
        f"qp={qp}, samples={images.shape[0]}, path=codec.forward(mode={vc_mode})"
    )
    for step in range(1, steps + 1):
        try:
            batch, refs = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch, refs = next(iterator)
        batch = batch.to(device)
        refs = refs.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            prev = refs if vc_mode == "inter" else None
            subbands = codec(
                current=batch,
                previous=prev,
                qp=qp,
                mode=vc_mode,
            ).transform.quantized_subbands.detach()
        entropy_out = codec.entropy(subbands)
        loss_rate = entropy_out.bpp.mean()
        loss_rate.backward()
        optimizer.step()

        bpp = float(entropy_out.bpp.mean().detach().item())
        history.append({"step": float(step), "bpp": bpp, "rate_loss": float(loss_rate.detach().item())})
        if step == 1 or step % max(1, log_every) == 0 or step == steps:
            elapsed = time.perf_counter() - start
            eta = elapsed / step * (steps - step)
            log(f"warmup step={step}/{steps} bpp={bpp:.6f} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    codec.entropy.eval()
    total = time.perf_counter() - start
    log(f"entropy warmup done in {total:.1f}s")
    return history


def _encode_x264_worker(
    *,
    idx: int,
    image_path: str,
    reference_path: str,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    crf: int,
    preset: str,
    bitstream_dir: str,
    vc_mode: str,
) -> tuple[int, int]:
    out_path = Path(bitstream_dir) / f"{idx:06d}.h264"
    if vc_mode == "inter":
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            reference_path,
            "-i",
            image_path,
            "-filter_complex",
            (
                "[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[ref];"
                "[1:v]scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[cur];"
                "[ref][cur]concat=n=2:v=1:a=0[v]"
            ),
            "-map",
            "[v]",
            "-frames:v",
            "2",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-g",
            "999",
            "-keyint_min",
            "999",
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            "-f",
            "h264",
            str(out_path),
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            image_path,
            "-frames:v",
            "1",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-f",
            "h264",
            str(out_path),
        ]
    _run(cmd)
    if vc_mode == "inter":
        probe_cmd = [
            ffprobe_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pkt_size,pict_type",
            "-of",
            "csv=p=0",
            str(out_path),
        ]
        probe_out = _run_capture(probe_cmd)
        frame_sizes: list[int] = []
        for line in probe_out.splitlines():
            parts = [part.strip() for part in line.split(",") if part.strip()]
            if not parts:
                continue
            try:
                frame_sizes.append(int(parts[0]))
            except ValueError:
                continue
        if len(frame_sizes) < 2:
            raise RuntimeError(f"expected at least 2 encoded frames for inter mode, got {len(frame_sizes)}")
        size_bytes = int(frame_sizes[1])
    else:
        size_bytes = int(out_path.stat().st_size)
    return idx, size_bytes


def compute_x264_bytes(
    *,
    items: list[PreparedItem],
    ffmpeg_bin: str,
    ffprobe_bin: str,
    crf: int,
    preset: str,
    workers: int,
    bitstream_dir: Path,
    keep_bitstreams: bool,
    vc_mode: str,
    log: Callable[[str], None],
) -> dict[int, int]:
    bitstream_dir.mkdir(parents=True, exist_ok=True)
    total = len(items)
    done = 0
    results: dict[int, int] = {}
    start = time.perf_counter()
    log(
        f"start x264 encoding: total={total}, crf={crf}, preset={preset}, "
        f"workers={workers}, mode={vc_mode}"
    )

    if workers <= 1:
        for item in items:
            idx, size = _encode_x264_worker(
                idx=item.index,
                image_path=str(item.image_path),
                reference_path=str(item.reference_path),
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                crf=crf,
                preset=preset,
                bitstream_dir=str(bitstream_dir),
                vc_mode=vc_mode,
            )
            results[idx] = size
            done += 1
            if done == 1 or done % 10 == 0 or done == total:
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (total - done)
                log(f"x264 progress {done}/{total} elapsed={elapsed:.1f}s eta={eta:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            future_map = {
                ex.submit(
                    _encode_x264_worker,
                    idx=item.index,
                    image_path=str(item.image_path),
                    reference_path=str(item.reference_path),
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    crf=crf,
                    preset=preset,
                    bitstream_dir=str(bitstream_dir),
                    vc_mode=vc_mode,
                ): item
                for item in items
            }
            for fut in as_completed(future_map):
                item = future_map[fut]
                try:
                    idx, size = fut.result()
                except Exception as exc:
                    raise RuntimeError(f"x264 encode failed for {item.image_path}: {exc}") from exc
                results[idx] = size
                done += 1
                if done == 1 or done % 10 == 0 or done == total:
                    elapsed = time.perf_counter() - start
                    eta = elapsed / done * (total - done)
                    log(f"x264 progress {done}/{total} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    if not keep_bitstreams:
        for p in bitstream_dir.glob("*.h264"):
            p.unlink(missing_ok=True)
    log(f"x264 encoding finished in {time.perf_counter() - start:.1f}s")
    return results


def compute_virtual_bpp(
    *,
    codec: VirtualCodec,
    items: list[PreparedItem],
    qp: int,
    batch_size: int,
    device: torch.device,
    vc_mode: str,
    log: Callable[[str], None],
) -> dict[int, float]:
    tensors = torch.stack([_load_image_tensor(item.image_path) for item in items], dim=0)  # [N, 1, H, W]
    refs = torch.stack([_load_image_tensor(item.reference_path) for item in items], dim=0)  # [N, 1, H, W]
    dataset = TensorDataset(tensors, refs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    out: dict[int, float] = {}
    start = time.perf_counter()
    n = len(items)
    done = 0
    log(
        f"start virtual bpp inference: total={n}, qp={qp}, batch_size={batch_size}, "
        f"path=codec.forward(mode={vc_mode})"
    )
    codec.eval()
    codec.entropy.eval()
    offset = 0
    with torch.no_grad():
        for batch, refs_batch in loader:
            batch = batch.to(device)
            refs_batch = refs_batch.to(device)
            prev = refs_batch if vc_mode == "inter" else None
            codec_out = codec(current=batch, previous=prev, qp=qp, mode=vc_mode)
            bpp_batch = codec_out.entropy.bpp.detach().cpu().numpy().tolist()
            for i, bpp in enumerate(bpp_batch):
                out[items[offset + i].index] = float(bpp)
            offset += len(bpp_batch)
            done += len(bpp_batch)
            if done == len(bpp_batch) or done % 10 == 0 or done == n:
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (n - done)
                log(f"virtual bpp progress {done}/{n} elapsed={elapsed:.1f}s eta={eta:.1f}s")
    log(f"virtual bpp finished in {time.perf_counter() - start:.1f}s")
    return out


def plot_scatter(records: list[dict[str, object]], out_path: Path, rho: float) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required to generate scatter plot. Please install matplotlib.") from exc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    colors = {"A_clear": "#1f77b4", "B_blur": "#2ca02c", "C_noise": "#d62728"}
    plt.figure(figsize=(8, 6), dpi=140)
    for group in ("A_clear", "B_blur", "C_noise"):
        xs = [float(r["virtual_bpp"]) for r in records if r["group"] == group]
        ys = [float(r["x264_bpp"]) for r in records if r["group"] == group]
        plt.scatter(xs, ys, s=20, alpha=0.75, label=group, c=colors[group])
    plt.xlabel("Virtual Codec BPP")
    plt.ylabel("x264 BPP (CRF=18)")
    plt.title(f"Virtual BPP vs x264 BPP | Spearman rho={rho:.4f}")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _group_spearman(records: list[dict[str, object]], group: str) -> tuple[float, float]:
    xs = [float(r["virtual_bpp"]) for r in records if r["group"] == group]
    ys = [float(r["x264_bpp"]) for r in records if r["group"] == group]
    rho, p = spearmanr(xs, ys)
    return float(rho), float(p)


def _fit_rate_calibration(records: list[dict[str, object]]) -> dict[str, float]:
    x = np.array([float(r["virtual_bpp"]) for r in records], dtype=np.float64)
    y = np.array([float(r["x264_bpp"]) for r in records], dtype=np.float64)
    log_x = np.log(np.clip(x, 1e-9, None))
    log_y = np.log(np.clip(y, 1e-9, None))
    slope, bias = np.polyfit(log_x, log_y, deg=1)
    return {"type": "log_affine", "slope": float(slope), "bias": float(bias)}


def _apply_rate_calibration(value: float, calibration: dict[str, float]) -> float:
    if calibration.get("type") != "log_affine":
        raise ValueError(f"unsupported calibration type: {calibration.get('type')}")
    slope = float(calibration["slope"])
    bias = float(calibration["bias"])
    return float(np.exp(slope * np.log(max(value, 1e-9)) + bias))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Virtual codec alignment correlation test with entropy warmup. "
            "Build A/B/C image groups, warm up entropy-only on full codec path, "
            "then compare virtual BPP vs x264 BPP."
        )
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_alignment"))
    parser.add_argument("--output-prefix", type=str, default="vc_corr_qp18_crf18")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume-entropy", type=Path, default=None)
    parser.add_argument("--save-entropy", type=Path, default=None)
    parser.add_argument("--num-per-group", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W", "H"))
    parser.add_argument("--blur-radius", type=float, default=1.5)
    parser.add_argument("--noise-sigma", type=float, default=0.08)
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--vc-mode", type=str, choices=("intra", "inter"), default="intra")
    parser.add_argument("--x264-preset", type=str, default="medium")
    parser.add_argument("--ffmpeg-bin", type=str, default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--warmup-lr", type=float, default=1e-3)
    parser.add_argument("--warmup-log-every", type=int, default=100)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--keep-bitstreams", action="store_true")
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = args.work_dir / "prepared"
    bitstream_dir = args.work_dir / "bitstreams"
    resize = tuple(args.resize) if args.resize is not None else None
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)

    log("prepare A/B/C images")
    items = prepare_abc_images(
        source_dir=args.source_dir,
        out_dir=prepared_dir,
        num_per_group=args.num_per_group,
        blur_radius=args.blur_radius,
        noise_sigma=args.noise_sigma,
        seed=args.seed,
        resize=resize,
        vc_mode=args.vc_mode,
        log=log,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = VirtualCodec().to(device)
    log(f"device={device}")
    if args.checkpoint is not None:
        _load_codec_from_checkpoint(codec, args.checkpoint, log)
    if args.resume_entropy is not None:
        _load_codec_from_checkpoint(codec, args.resume_entropy, log)

    images_tensor = torch.stack([_load_image_tensor(item.image_path) for item in items], dim=0)
    refs_tensor = torch.stack([_load_image_tensor(item.reference_path) for item in items], dim=0)
    warmup_history: list[dict[str, float]] = []
    if args.skip_warmup:
        log("skip warmup as requested")
        codec.entropy.eval()
    else:
        warmup_history = warmup_entropy_only(
            codec=codec,
            images=images_tensor,
            references=refs_tensor,
            qp=args.qp,
            steps=args.warmup_steps,
            batch_size=args.batch_size,
            lr=args.warmup_lr,
            log_every=args.warmup_log_every,
            seed=args.seed,
            device=device,
            vc_mode=args.vc_mode,
            log=log,
        )
        entropy_out = args.save_entropy
        if entropy_out is None:
            entropy_out = args.work_dir / "entropy_warmed.pt"
        entropy_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"entropy": codec.entropy.state_dict(), "qp": args.qp}, entropy_out)
        log(f"saved warmed entropy weights to {entropy_out}")

    virtual_bpp = compute_virtual_bpp(
        codec=codec,
        items=items,
        qp=args.qp,
        batch_size=args.batch_size,
        device=device,
        vc_mode=args.vc_mode,
        log=log,
    )
    x264_bytes = compute_x264_bytes(
        items=items,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        crf=args.crf,
        preset=args.x264_preset,
        workers=max(1, int(args.workers)),
        bitstream_dir=bitstream_dir,
        keep_bitstreams=args.keep_bitstreams,
        vc_mode=args.vc_mode,
        log=log,
    )

    records: list[dict[str, object]] = []
    for item in items:
        encoded_width, encoded_height = _encoded_frame_shape(item.image_path)
        x264_bytes_i = int(x264_bytes[item.index])
        records.append(
            {
                "index": item.index,
                "group": item.group,
                "source_path": item.source_path,
                "image_path": str(item.image_path),
                "encoded_width": encoded_width,
                "encoded_height": encoded_height,
                "virtual_bpp": float(virtual_bpp[item.index]),
                "x264_bytes": x264_bytes_i,
                "x264_bpp": float(x264_bytes_i * 8.0 / (encoded_width * encoded_height)),
            }
        )

    calibration = _fit_rate_calibration(records)
    for record in records:
        raw_virtual_bpp = float(record["virtual_bpp"])
        x264_bpp = float(record["x264_bpp"])
        calibrated_bpp = _apply_rate_calibration(raw_virtual_bpp, calibration)
        record["virtual_bpp_calibrated"] = calibrated_bpp
        record["vc_to_x264_ratio_raw"] = float(raw_virtual_bpp / max(x264_bpp, 1e-9))
        record["vc_to_x264_ratio_calibrated"] = float(calibrated_bpp / max(x264_bpp, 1e-9))

    x = [float(r["virtual_bpp"]) for r in records]
    y = [float(r["x264_bpp"]) for r in records]
    rho, p_value = spearmanr(x, y)
    rho = float(rho)
    p_value = float(p_value)
    group_rho = {}
    for group in ("A_clear", "B_blur", "C_noise"):
        grho, gp = _group_spearman(records, group)
        group_rho[group] = {"rho": grho, "p_value": gp}

    def _mean_for(group: str, key: str) -> float:
        vals = [float(r[key]) for r in records if r["group"] == group]
        return float(np.mean(vals))

    def _mean_abs_log_gap(key: str) -> float:
        vals = [
            abs(np.log(max(float(r[key]), 1e-9)) - np.log(max(float(r["x264_bpp"]), 1e-9)))
            for r in records
        ]
        return float(np.mean(vals))

    mean_bpp = {g: _mean_for(g, "virtual_bpp") for g in ("A_clear", "B_blur", "C_noise")}
    mean_bpp_calibrated = {g: _mean_for(g, "virtual_bpp_calibrated") for g in ("A_clear", "B_blur", "C_noise")}
    mean_bytes = {g: _mean_for(g, "x264_bytes") for g in ("A_clear", "B_blur", "C_noise")}
    mean_x264_bpp = {g: _mean_for(g, "x264_bpp") for g in ("A_clear", "B_blur", "C_noise")}
    mean_ratio_raw = {g: _mean_for(g, "vc_to_x264_ratio_raw") for g in ("A_clear", "B_blur", "C_noise")}
    mean_ratio_calibrated = {
        g: _mean_for(g, "vc_to_x264_ratio_calibrated") for g in ("A_clear", "B_blur", "C_noise")
    }
    mae_log_gap_raw = _mean_abs_log_gap("virtual_bpp")
    mae_log_gap_calibrated = _mean_abs_log_gap("virtual_bpp_calibrated")
    noise_outlier_suspect = bool(
        mean_bpp["C_noise"] < min(mean_bpp["A_clear"], mean_bpp["B_blur"])
        and mean_x264_bpp["C_noise"] > max(mean_x264_bpp["A_clear"], mean_x264_bpp["B_blur"])
    )

    scatter_path = args.work_dir / f"{args.output_prefix}.scatter.png"
    plot_generated = False
    plot_error: str | None = None
    if args.no_plot:
        log("skip scatter plot because --no-plot is set")
    else:
        try:
            plot_scatter(records, scatter_path, rho=rho)
            plot_generated = True
            log(f"saved scatter plot to {scatter_path}")
        except Exception as exc:
            plot_error = str(exc)
            log(f"scatter plot skipped: {plot_error}")

    summary = {
        "settings": {
            "source_dir": str(args.source_dir),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "checkpoint": None if args.checkpoint is None else str(args.checkpoint),
            "resume_entropy": None if args.resume_entropy is None else str(args.resume_entropy),
            "num_per_group": args.num_per_group,
            "seed": args.seed,
            "resize": list(resize) if resize is not None else None,
            "blur_radius": args.blur_radius,
            "noise_sigma": args.noise_sigma,
            "qp": args.qp,
            "crf": args.crf,
            "vc_mode": args.vc_mode,
            "x264_preset": args.x264_preset,
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": args.batch_size,
            "warmup_steps": args.warmup_steps,
            "warmup_lr": args.warmup_lr,
            "skip_warmup": bool(args.skip_warmup),
        },
        "spearman": {"rho": rho, "p_value": p_value},
        "group_spearman": group_rho,
        "group_mean_virtual_bpp": mean_bpp,
        "group_mean_virtual_bpp_calibrated": mean_bpp_calibrated,
        "group_mean_x264_bytes": mean_bytes,
        "group_mean_x264_bpp": mean_x264_bpp,
        "group_mean_vc_to_x264_ratio_raw": mean_ratio_raw,
        "group_mean_vc_to_x264_ratio_calibrated": mean_ratio_calibrated,
        "rate_calibration": {
            **calibration,
            "mean_abs_log_gap_raw": mae_log_gap_raw,
            "mean_abs_log_gap_calibrated": mae_log_gap_calibrated,
        },
        "diagnosis": {
            "healthy_expected_rho_gt_0.85": bool(rho > 0.85),
            "noise_group_outlier_suspect": noise_outlier_suspect,
        },
        "outputs": {
            "scatter_png": str(scatter_path),
            "plot_generated": plot_generated,
            "plot_error": plot_error,
            "records_csv": str(args.work_dir / f"{args.output_prefix}.records.csv"),
            "records_json": str(args.work_dir / f"{args.output_prefix}.records.json"),
            "summary_json": str(args.work_dir / f"{args.output_prefix}.summary.json"),
            "rate_calibration_json": str(args.work_dir / f"{args.output_prefix}.rate_calibration.json"),
            "warmup_history_json": str(args.work_dir / f"{args.output_prefix}.warmup_history.json"),
        },
    }

    records_csv = Path(summary["outputs"]["records_csv"])
    records_json = Path(summary["outputs"]["records_json"])
    summary_json = Path(summary["outputs"]["summary_json"])
    rate_calibration_json = Path(summary["outputs"]["rate_calibration_json"])
    warmup_json = Path(summary["outputs"]["warmup_history_json"])

    with records_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "group",
                "source_path",
                "image_path",
                "encoded_width",
                "encoded_height",
                "virtual_bpp",
                "virtual_bpp_calibrated",
                "x264_bytes",
                "x264_bpp",
                "vc_to_x264_ratio_raw",
                "vc_to_x264_ratio_calibrated",
            ],
        )
        writer.writeheader()
        writer.writerows(records)
    records_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rate_calibration_json.write_text(json.dumps(summary["rate_calibration"], indent=2), encoding="utf-8")
    warmup_json.write_text(json.dumps(warmup_history, indent=2), encoding="utf-8")

    log(
        "done. "
        f"rho={rho:.4f}, p={p_value:.3e}, "
        f"raw_log_gap={mae_log_gap_raw:.4f}, cal_log_gap={mae_log_gap_calibrated:.4f}, "
        f"healthy_rho_gt_0.85={summary['diagnosis']['healthy_expected_rho_gt_0.85']}, "
        f"noise_outlier_suspect={noise_outlier_suspect}"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
