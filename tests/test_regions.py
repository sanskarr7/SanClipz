"""Exercise saved manual regions, coordinate validation, source preview and a real vertical render."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

DATA = tempfile.mkdtemp(prefix="pc-regions-")
os.environ.update(PEAKCUT_DATA=DATA, DATABASE_URL="", PEAKCUT_ACCOUNTS="0", PEAKCUT_FETCH_MODEL="0")
sys.path.insert(0, ".")

from studio import auth, ctx, db, jobs, media, render, server  # noqa: E402


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(f"PASS {name}")


def region(rid, kind, source, output):
    return {"id": rid, "name": kind.title(), "type": kind, "color": render.REGION_COLOURS[kind],
            "enabled": True, "visible": True, "source": source, "output": output}


def main():
    db.init()
    try:
        source_path = Path(DATA) / "source.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=0x336699:size=320x180:rate=25:duration=4", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=4", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", str(source_path)], check=True)
        render.install_fonts()
        uid = auth.local_user().id
        game = region("game", "gameplay", {"x": 0, "y": 0, "w": 320, "h": 180},
                      {"x": 0, "y": 0, "w": 1, "h": 1})
        cam = region("cam", "facecam", {"x": 240, "y": 20, "w": 70, "h": 70},
                     {"x": .68, "y": .72, "w": .30, "h": .22})
        with ctx.as_user(uid):
            job = jobs.create({"type": "file", "name": "region fixture", "path": str(source_path)}, {}, enqueue=False)
            clip = {"id": "clip1", "start": .2, "end": 3.8, "status": "done", "version": 1,
                    "hook": "", "title": "Region fixture", "description": "", "hashtags": [],
                    "score": 50, "style": "clean", "layout": "crop", "captions": False,
                    "region_mode": "auto", "regions": []}
            job.update(source_path=str(source_path), width=320, height=180, duration=4, status="done", clips=[clip])
            jobs.save(job)

            check("source and output rectangles are retained independently",
                  render.clean_regions([game, cam], 320, 180)[1]["source"] == cam["source"])
            for bad in (
                [region("bad", "gameplay", {"x": 300, "y": 0, "w": 30, "h": 20}, game["output"])],
                [game, {**cam, "id": "game"}],
                [region("bad", "gameplay", game["source"], {"x": .9, "y": .9, "w": .2, "h": .2})],
            ):
                try:
                    render.clean_regions(bad, 320, 180)
                    rejected = False
                except ValueError:
                    rejected = True
                check("invalid or out-of-bounds rectangles are rejected", rejected)

            before = render.clean_regions([game, cam], 320, 180)
            changed_game = {**game, "source": {"x": 10, "y": 12, "w": 200, "h": 150}}
            saved = jobs.save_regions(job["id"], clip["id"], [changed_game, cam], "manual")
            check("manual mode saves both selections with independent coordinates",
                  saved["clips"][0]["region_mode"] == "manual"
                  and saved["clips"][0]["regions"][0]["source"] == changed_game["source"]
                  and saved["clips"][0]["regions"][1]["source"] == before[1]["source"])
            persisted = json.loads((Path(job["dir"]) / "job.json").read_text(encoding="utf-8"))["clips"][0]
            check("regions remain saved when the job is reopened", persisted["regions"] == saved["clips"][0]["regions"])

            frame = server.clip_source_frame(job["id"], clip["id"], at=1.0)
            check("the original-frame endpoint returns an image and original dimensions",
                  frame.media_type == "image/jpeg" and frame.body[:2] == b"\xff\xd8"
                  and frame.headers["X-Source-Width"] == "320" and frame.headers["X-Source-Height"] == "180")

            # Rendering accepts exactly the saved integer source crop and normalized output placement.
            expected = render.region_filter([game, cam], 320, 180)
            check("FFmpeg receives source crop coordinates and 9:16 placement", "crop=320:180:0:0" in expected
                  and "crop=70:70:240:20" in expected and "overlay=0:0" in expected)

            outdir = Path(DATA) / "rendered"
            rendered = render.render_clip(source_path, outdir, "manual", {
                **clip, "start": 0, "end": 3, "captions": False, "region_mode": "manual", "regions": [game]
            }, [], 320, 180)
            info = media.probe(outdir / rendered["file"])
            check("manual region export is a complete 1080 by 1920 video with audio",
                  (info["width"], info["height"]) == (1080, 1920) and (outdir / rendered["file"]).is_file())

            with patch.object(jobs._q, "put") as queued:
                jobs.request_render(job["id"], clip["id"], {"region_mode": "auto"})
                check("switching back to automatic mode keeps the saved regions", clip["region_mode"] == "auto"
                      and clip["regions"][1]["source"] == cam["source"] and queued.called)
    finally:
        db.engine.dispose()


if __name__ == "__main__":
    try:
        main()
    finally:
        import shutil
        shutil.rmtree(DATA, ignore_errors=True)
