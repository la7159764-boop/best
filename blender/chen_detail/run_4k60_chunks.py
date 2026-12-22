"""Crash-proof chunked driver for Chen's 4K 60fps 10-second (600-frame) showcase render.
Runs Blender 5.3 in clean 15-frame batches with a dedicated temp directory wiped after every chunk,
preventing Cycles tile-buffer EXR accumulation from ever exhausting C:/ or D:/ free space.
Automatically verifies all 600 frames and encodes the final 4K 60fps MP4 once complete.
"""
from pathlib import Path
import os, sys, time, shutil, subprocess

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'deliverables' / '陈同学精修'
WORK = ROOT / 'artifacts' / 'chen-detail'
FRAME_DIR = WORK / 'showcase_4k60_frames'
BLENDER_TMP = WORK / 'blender_tmp'
BLEND = OUT / '陈同学 · 发丝与材质精修.blend'
SCRIPT = HERE / 'render_4k60_showcase.py'
BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'

TOTAL_FRAMES = 600
CHUNK_SIZE = 15
FPS = 60


def clean_temp():
    shutil.rmtree(BLENDER_TMP, ignore_errors=True)
    BLENDER_TMP.mkdir(parents=True, exist_ok=True)


def missing_frames():
    miss = []
    for i in range(TOTAL_FRAMES):
        p = FRAME_DIR / f'frame_{i:04d}.png'
        if not p.exists() or p.stat().st_size < 100000:
            miss.append(i)
    return miss


def main():
    t0 = time.time()
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['TEMP'] = str(BLENDER_TMP)
    env['TMP'] = str(BLENDER_TMP)

    for start in range(0, TOTAL_FRAMES, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, TOTAL_FRAMES)
        # Skip chunk if all frames in range already exist
        if all((FRAME_DIR / f'frame_{i:04d}.png').exists() and (FRAME_DIR / f'frame_{i:04d}.png').stat().st_size > 100000 for i in range(start, end)):
            continue
        clean_temp()
        t_c = time.time()
        cmd = [BLENDER, '-b', str(BLEND), '-P', str(SCRIPT), '--', 'chunk', str(start), str(end)]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(f'[Driver] Chunk {start}..{end} failed (rc={res.returncode}), retrying once...', flush=True)
            print(res.stdout[-500:], res.stderr[-500:], flush=True)
            clean_temp()
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f'Chunk {start}..{end} failed twice: {res.stderr[-800:]}')
        clean_temp()
        done_cnt = TOTAL_FRAMES - len(missing_frames())
        elapsed_min = (time.time() - t0) / 60.0
        chunk_s = time.time() - t_c
        rem_chunks = max(0, (TOTAL_FRAMES - done_cnt + CHUNK_SIZE - 1) // CHUNK_SIZE)
        eta_min = rem_chunks * chunk_s / 60.0
        d_free = shutil.disk_usage(Path(__file__).resolve().anchor).free / (1024 ** 3)
        print(f'[Driver] Chunk {start:03d}..{end-1:03d} OK in {chunk_s:.1f}s | total={done_cnt}/{TOTAL_FRAMES} | D_free={d_free:.2f}GB | ETA={eta_min:.1f}min', flush=True)

    miss = missing_frames()
    assert not miss, f'Still missing frames: {miss[:10]}'

    # Save 5 verification snapshots before deleting PNG sequence
    for fv in (0, 150, 300, 450, 599):
        shutil.copy2(FRAME_DIR / f'frame_{fv:04d}.png', WORK / f'verify_4k60_f{fv:04d}.png')

    out_mp4 = OUT / '陈同学 · 4K60帧360度微风精修展示.mp4'
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    cmd = [
        ffmpeg, '-y',
        '-framerate', str(FPS),
        '-i', str(FRAME_DIR / 'frame_%04d.png'),
        '-c:v', 'libx264',
        '-profile:v', 'high',
        '-level:v', '5.2',
        '-pix_fmt', 'yuv420p',
        '-crf', '16',
        '-movflags', '+faststart',
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {res.stderr}')
    print(f'[Driver] ENCODED {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB) | total_time={(time.time()-t0)/60:.1f}min', flush=True)

    # Clean up bulky temp frame PNGs, temp dir, and 5s Warp bin cache
    shutil.rmtree(FRAME_DIR, ignore_errors=True)
    shutil.rmtree(BLENDER_TMP, ignore_errors=True)
    bin_5s = WORK / 'hair_breeze_120f_5s.bin'
    if bin_5s.exists():
        bin_5s.unlink()
    print('[Driver] ALL 4K60 SHOWCASE DONE & TEMP CLEANED', flush=True)


if __name__ == '__main__':
    main()
