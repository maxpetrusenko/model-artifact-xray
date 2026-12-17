"""Render scripts/demo_canvas.html from results/demo_xray.json into MP4 and GIF."""

from __future__ import annotations

import functools
import shutil
import subprocess
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
FFMPEG = Path("/opt/homebrew/bin/ffmpeg")
OUT_MP4 = ROOT / "docs" / "assets" / "xray-demo.mp4"
OUT_GIF = ROOT / "docs" / "assets" / "xray-demo.gif"
KEYFRAME_1 = Path("/tmp/xray_frame_1.png")
KEYFRAME_4 = Path("/tmp/xray_frame_4.png")

FPS = 25
DURATION_MS = 8000
TOTAL_FRAMES = (DURATION_MS * FPS) // 1000


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def main() -> None:
    if not FFMPEG.exists():
        raise FileNotFoundError(f"ffmpeg not found at {FFMPEG}")
    if not (ROOT / "results" / "demo_xray.json").exists():
        raise FileNotFoundError(
            "results/demo_xray.json missing; run generate_demo_results.py first"
        )

    handler = functools.partial(_QuietHandler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{server.server_port}/scripts/demo_canvas.html"

    try:
        with tempfile.TemporaryDirectory() as frames_dir_str:
            frames_dir = Path(frames_dir_str)
            with sync_playwright() as p:
                chrome_path = Path(
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
                )
                if chrome_path.exists():
                    browser = p.chromium.launch(channel="chrome", headless=True)
                else:
                    browser = p.chromium.launch(headless=True)
                page = browser.new_page(
                    viewport={"width": 1280, "height": 800},
                    device_scale_factor=1,
                )
                page.goto(url, wait_until="networkidle")
                page.wait_for_function("() => Boolean(document.querySelector('.row-card'))")

                for idx in range(TOTAL_FRAMES):
                    t_ms = int((idx / (TOTAL_FRAMES - 1)) * DURATION_MS)
                    page.evaluate("(ms) => window.__setTime(ms)", t_ms)
                    frame_path = frames_dir / f"frame_{idx:04d}.png"
                    page.screenshot(path=str(frame_path))

                browser.close()

            # Frame 40 (~1.6s: early scan) and frame 165 (~6.6s: peak multi-lane alerts)
            shutil.copyfile(frames_dir / "frame_0040.png", KEYFRAME_1)
            shutil.copyfile(frames_dir / "frame_0165.png", KEYFRAME_4)

            subprocess.run(
                [
                    str(FFMPEG),
                    "-y",
                    "-framerate",
                    str(FPS),
                    "-i",
                    str(frames_dir / "frame_%04d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-crf",
                    "18",
                    str(OUT_MP4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            palette = frames_dir / "palette.png"
            vf_filter = "fps=15,scale=1100:-1:flags=lanczos"
            subprocess.run(
                [
                    str(FFMPEG),
                    "-y",
                    "-framerate",
                    str(FPS),
                    "-i",
                    str(frames_dir / "frame_%04d.png"),
                    "-vf",
                    f"{vf_filter},palettegen=stats_mode=diff",
                    str(palette),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                [
                    str(FFMPEG),
                    "-y",
                    "-framerate",
                    str(FPS),
                    "-i",
                    str(frames_dir / "frame_%04d.png"),
                    "-i",
                    str(palette),
                    "-lavfi",
                    f"{vf_filter}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                    str(OUT_GIF),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
    finally:
        server.shutdown()
        server.server_close()

    mp4_bytes = OUT_MP4.stat().st_size
    gif_bytes = OUT_GIF.stat().st_size
    if gif_bytes > 4 * 1024 * 1024:
        raise RuntimeError(f"GIF exceeded 4.0 MB cap: {gif_bytes} bytes")
    print(f"Rendered {OUT_MP4} ({mp4_bytes} bytes) and {OUT_GIF} ({gif_bytes} bytes)")
    print(f"Keyframes saved to {KEYFRAME_1} and {KEYFRAME_4}")


if __name__ == "__main__":
    main()
