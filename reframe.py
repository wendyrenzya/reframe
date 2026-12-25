#!/usr/bin/env python3
"""
reframe.py -- Convert a landscape video clip to vertical (9:16 by default).

Dua mode, dipilih OTOMATIS per klip (bukan per-frame, biar gak ada layout
yang tiba-tiba lompat di tengah video):

  - SINGLE-FOCUS: 1 wajah dominan, crop ngikutin posisinya (panning).
  - SPLIT-SCREEN: kalau 2 orang konsisten kedeteksi bareng (misal podcast/
    interview 2 orang) -- frame vertical dibagi 2 (atas-bawah), masing-
    masing setengah ngikutin 1 orang secara independen.

Kenapa split-screen, bukan "gonta-ganti fokus ke siapa yang lagi ngomong":
active-speaker-detection yang akurat (dari gerakan mulut/audio) butuh
tuning di banyak footage asli. Split-screen jauh
lebih robust: gak perlu nebak siapa yang ngomong, dan ini juga pola yang
dipakai kebanyakan tool clip-generator buat kasus 2-orang.

3+ orang di frame: fallback ke SINGLE-FOCUS (wajah terbesar) -- belum ada
skema layout buat 3+ orang di v1 ini, sengaja gak dipaksain daripada bikin
hasil yang belum jelas benar-salahnya.

Usage:
    python reframe.py input.mp4 output.mp4 [--aspect 9:16] [--sample-rate 5]
                       [--split-threshold 0.3]

"""
import argparse
import subprocess
import sys

import cv2
import mediapipe as mp

MAX_TRACKED_FACES = 2  # v1 cuma handle sampe 2 orang (split-screen), lebih dari itu fallback single-focus


def parse_aspect(s):
    w, h = s.split(":")
    return int(w) / int(h)


def detect_faces_per_frame(video_path, sample_rate):
    """Balikin list (frame_index, [(center_x_normalized, size), ...]) buat
    tiap frame yang DI-SAMPLE. List wajah diurutin dari yang paling gede,
    dipotong maksimal MAX_TRACKED_FACES + 1 (biar tau kalau ada >2 orang,
    tanpa perlu nyimpen semuanya)."""
    mp_face = mp.solutions.face_detection
    cap = cv2.VideoCapture(video_path)
    results = []

    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_rate == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                out = detector.process(rgb)
                faces = []
                if out.detections:
                    for d in out.detections:
                        box = d.location_data.relative_bounding_box
                        size = box.width * box.height
                        center_x = box.xmin + box.width / 2
                        faces.append((center_x, size))
                    faces.sort(key=lambda f: f[1], reverse=True)
                    faces = faces[: MAX_TRACKED_FACES + 1]
                results.append((frame_idx, faces))
            frame_idx += 1

    total_frames = frame_idx
    cap.release()
    return results, total_frames


def decide_mode(samples, split_threshold, three_plus_threshold=0.3):
    """Keputusan GLOBAL per klip (bukan per-frame).

    1. split-screen kalau proporsi frame dengan >=2 wajah ngelewatin
       split_threshold.
    2. TAPI kalau proporsi frame dengan >=3 wajah (di antara yang >=2 tadi)
       ngelewatin three_plus_threshold, batal ke split -- balik ke single.
       Ini buat nyegah bug: split-screen cuma punya 2 slot (A/B), jadi
       kalau 3+ orang, track_two_faces bakal diam-diam mbuang orang
       ke-3+ tiap frame tanpa ada tanda apa-apa. Mending jujur fallback
       ke single-focus daripada salah diam-diam kayak gitu."""
    if not samples:
        return "single"
    two_plus = sum(1 for _, faces in samples if len(faces) >= 2)
    ratio_multi = two_plus / len(samples)
    if ratio_multi < split_threshold:
        return "single"

    three_plus = sum(1 for _, faces in samples if len(faces) >= 3)
    ratio_three_plus = three_plus / len(samples)
    if ratio_three_plus >= three_plus_threshold:
        return "single"

    return "split"


def track_two_faces(samples, total_frames):
    """Assign posisi wajah per frame ke track 'A' (biasanya kiri) dan 'B'
    (biasanya kanan), pakai nearest-neighbor sederhana ke posisi terakhir
    yang diketahui masing-masing track. Balikin dict {A: [pos...], B: [pos...]}
    sepanjang total_frames, udah di-forward-fill + smoothing."""
    sample_dict = dict(samples)
    track_a_last, track_b_last = 0.35, 0.65  # asumsi awal: A kiri, B kanan
    track_a_raw = [None] * total_frames
    track_b_raw = [None] * total_frames

    for i in range(total_frames):
        faces = sample_dict.get(i)
        if faces is None:
            continue
        centers = [c for c, _ in faces[:2]]
        if len(centers) == 0:
            continue
        if len(centers) == 1:
            # cuma 1 wajah kedeteksi di frame ini -- update track yang paling deket
            c = centers[0]
            if abs(c - track_a_last) <= abs(c - track_b_last):
                track_a_raw[i] = c
                track_a_last = c
            else:
                track_b_raw[i] = c
                track_b_last = c
        else:
            # 2 wajah -- coba 2 kemungkinan pasangan, pilih yang total jaraknya paling kecil
            c1, c2 = centers[0], centers[1]
            cost_same = abs(c1 - track_a_last) + abs(c2 - track_b_last)
            cost_swap = abs(c2 - track_a_last) + abs(c1 - track_b_last)
            if cost_same <= cost_swap:
                track_a_raw[i], track_b_raw[i] = c1, c2
            else:
                track_a_raw[i], track_b_raw[i] = c2, c1
            track_a_last, track_b_last = track_a_raw[i], track_b_raw[i]

    return {
        "A": _fill_and_smooth_series(track_a_raw, default=0.35),
        "B": _fill_and_smooth_series(track_b_raw, default=0.65),
    }


def _fill_and_smooth_series(raw, default, smoothing=0.15):
    filled = []
    last = default
    for v in raw:
        if v is not None:
            last = v
        filled.append(last)
    smoothed = []
    ema = filled[0] if filled else default
    for v in filled:
        ema = smoothing * v + (1 - smoothing) * ema
        smoothed.append(ema)
    return smoothed


def fill_and_smooth_single(samples, total_frames, smoothing=0.15):
    """Ambil wajah TERBESAR per frame
    (samples di sini udah dalam bentuk list-of-faces per frame, jadi tinggal
    ambil elemen pertama yang udah keurut dari gede ke kecil)."""
    sample_dict = dict(samples)
    any_detection = any(len(faces) > 0 for _, faces in samples)
    if not any_detection or total_frames == 0:
        return [0.5] * total_frames, False

    raw = [None] * total_frames
    for i in range(total_frames):
        faces = sample_dict.get(i)
        if faces:
            raw[i] = faces[0][0]  # udah diurutin dari gede ke kecil

    return _fill_and_smooth_series(raw, default=0.5, smoothing=smoothing), True


def crop_region(frame, center_x_norm, crop_w, crop_h, src_w, src_h):
    center_x_px = int(center_x_norm * src_w)
    x0 = max(0, min(src_w - crop_w, center_x_px - crop_w // 2))
    y0 = max(0, (src_h - crop_h) // 2)
    return frame[y0 : y0 + crop_h, x0 : x0 + crop_w]


def reframe(input_path, output_path, aspect="9:16", sample_rate=5, split_threshold=0.3, three_plus_threshold=0.3):
    aspect_ratio = parse_aspect(aspect)

    samples, total_frames = detect_faces_per_frame(input_path, sample_rate)
    mode = decide_mode(samples, split_threshold, three_plus_threshold)
    print(f"INFO: mode dipilih = {mode}", file=sys.stderr)

    cap = cv2.VideoCapture(input_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    out_w = int(src_h * aspect_ratio)
    if out_w > src_w:
        out_w = src_w
        out_h = int(src_w / aspect_ratio)
    else:
        out_h = src_h

    video_only_path = output_path + ".video_only.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    if mode == "single":
        centers, found = fill_and_smooth_single(samples, total_frames)
        if not found:
            print("WARNING: gak ada wajah kedeteksi, fallback ke center-crop statis", file=sys.stderr)
        writer = cv2.VideoWriter(video_only_path, fourcc, fps, (out_w, out_h))
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            c = centers[frame_idx] if frame_idx < len(centers) else 0.5
            cropped = crop_region(frame, c, out_w, out_h, src_w, src_h)
            writer.write(cropped)
            frame_idx += 1
        writer.release()

    else:  # split
        tracks = track_two_faces(samples, total_frames)
        half_h = out_h // 2
        # Potongan tiap orang berasio sama dengan setengah frame hasil (supaya tidak
        # gepeng), dan selebar maksimal setengah video sumber.
        part_w = min(src_w // 2, out_w * 2)
        part_h = min(src_h, part_w * half_h // out_w)
        writer = cv2.VideoWriter(video_only_path, fourcc, fps, (out_w, half_h * 2))
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ca = tracks["A"][frame_idx] if frame_idx < len(tracks["A"]) else 0.35
            cb = tracks["B"][frame_idx] if frame_idx < len(tracks["B"]) else 0.65
            crop_a = crop_region(frame, ca, part_w, part_h, src_w, src_h)
            crop_b = crop_region(frame, cb, part_w, part_h, src_w, src_h)
            crop_a = cv2.resize(crop_a, (out_w, half_h))
            crop_b = cv2.resize(crop_b, (out_w, half_h))
            stacked = cv2.vconcat([crop_a, crop_b])
            writer.write(stacked)
            frame_idx += 1
        writer.release()

    cap.release()

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_only_path,
            "-i", input_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-shortest",
            output_path,
        ],
        check=True,
    )
    subprocess.run(["rm", "-f", video_only_path])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="path video sumber")
    parser.add_argument("output", help="path video hasil (vertical)")
    parser.add_argument("--aspect", default="9:16", help="aspect ratio target, default 9:16")
    parser.add_argument(
        "--sample-rate", type=int, default=5,
        help="deteksi wajah tiap N frame, interpolasi di antaranya (default 5)",
    )
    parser.add_argument(
        "--split-threshold", type=float, default=0.3,
        help="proporsi frame ber-2-wajah minimal buat masuk mode split-screen (default 0.3)",
    )
    parser.add_argument(
        "--three-plus-threshold", type=float, default=0.3,
        help="proporsi frame ber-3-wajah-lebih yang bikin batal split, fallback ke single (default 0.3)",
    )
    args = parser.parse_args()
    reframe(args.input, args.output, args.aspect, args.sample_rate, args.split_threshold, args.three_plus_threshold)
