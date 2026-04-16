import argparse
import asyncio
import csv
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import websockets

import config

# Force unbuffered output for real-time logging
import functools
print = functools.partial(print, flush=True)


def resolve_stream_url(url):
    """Resolve YouTube/etc URLs to direct stream URLs via yt-dlp."""
    if "youtube.com" in url or "youtu.be" in url:
        import yt_dlp

        with yt_dlp.YoutubeDL({"format": "best[height<=720]", "quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)
            return info["url"]
    return url


def load_known_faces(known_dir, app):
    """Pre-compute face encodings for all photos in known_dir."""
    known_dir = Path(known_dir)
    embeddings = {}
    for img_path in sorted(known_dir.glob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [WARN] Could not read {img_path.name}, skipping")
            continue
        faces = app.get(img)
        if not faces:
            print(f"  [WARN] No face detected in {img_path.name}, skipping")
            continue
        name = img_path.stem.replace("_", " ")
        embeddings[name] = faces[0].embedding / np.linalg.norm(faces[0].embedding)
        print(f"  Loaded: {name}")
    return embeddings


def save_match(frame, face, person_name, similarity, matches_dir):
    """Save a screenshot with bounding box and log the match."""
    ts = datetime.now()
    ts_str = ts.strftime("%Y%m%d_%H%M%S")

    os.makedirs(matches_dir, exist_ok=True)

    if config.SAVE_SCREENSHOTS:
        annotated = frame.copy()
        box = face.bbox.astype(int)
        cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        label = f"{person_name} ({similarity:.2f})"
        cv2.putText(
            annotated, label, (box[0], box[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )
        filename = f"{person_name.replace(' ', '_')}_{ts_str}.jpg"
        cv2.imwrite(os.path.join(matches_dir, filename), annotated)
    else:
        filename = ""

    log_path = os.path.join(matches_dir, "matches.log")
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([ts.isoformat(), person_name, f"{similarity:.4f}", filename])

    print(f"  >>> MATCH: {person_name} (similarity={similarity:.3f}) at {ts_str}")


def decode_frame(data):
    """Decode binary WebSocket message into an OpenCV frame."""
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


async def _ws_capture(url, frame_slot, lock, stop_event):
    """Async WebSocket capture loop."""
    backoff = 1
    while not stop_event.is_set():
        try:
            async with websockets.connect(url, max_size=10 * 1024 * 1024) as ws:
                print(f"[CAPTURE] Connected to WebSocket: {url}")
                backoff = 1
                async for message in ws:
                    if stop_event.is_set():
                        break
                    if isinstance(message, bytes):
                        frame = decode_frame(message)
                    else:
                        # Text message — could be base64-encoded image
                        import base64
                        frame = decode_frame(base64.b64decode(message))
                    if frame is not None:
                        with lock:
                            frame_slot[0] = frame
        except Exception as e:
            print(f"[CAPTURE] Error: {e} — retrying in {backoff}s")
            stop_event.wait(backoff)
            backoff = min(backoff * 2, 30)


def capture_thread_ws(url, frame_slot, lock, stop_event):
    """Run the async WebSocket capture in its own event loop."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(_ws_capture(url, frame_slot, lock, stop_event))


def capture_thread_cv(url, frame_slot, lock, stop_event):
    """Capture from a regular stream URL (RTMP, RTSP, HLS, file, etc.)."""
    backoff = 1
    while not stop_event.is_set():
        try:
            stream_url = resolve_stream_url(url)
            cap = cv2.VideoCapture(stream_url)
            if not cap.isOpened():
                raise ConnectionError("Could not open stream")
            print(f"[CAPTURE] Connected to stream")
            backoff = 1

            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    print("[CAPTURE] Frame read failed, reconnecting...")
                    break
                with lock:
                    frame_slot[0] = frame

            cap.release()
        except Exception as e:
            print(f"[CAPTURE] Error: {e} — retrying in {backoff}s")
            stop_event.wait(backoff)
            backoff = min(backoff * 2, 30)


def draw_box(display, box, label, color=(0, 255, 0)):
    """Draw a bounding box and label on the frame."""
    cv2.rectangle(display, (box[0], box[1]), (box[2], box[3]), color, 2)
    # Label background
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(display, (box[0], box[1] - th - 10), (box[0] + tw, box[1]), color, -1)
    cv2.putText(
        display, label, (box[0], box[1] - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2,
    )


def process_loop(frame_slot, lock, known_names, known_matrix, app, stop_event):
    """Process frames from the shared slot and match against known faces."""
    cooldowns = {}
    frame_count = 0

    print("[PROCESS] Waiting for frames...")
    while not stop_event.is_set():
        with lock:
            frame = frame_slot[0]

        if frame is None:
            time.sleep(0.05)
            continue

        frame_count += 1
        if frame_count % config.PROCESS_EVERY_N != 0:
            # Still show the live feed on non-processed frames
            cv2.imshow("Face Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
                break
            continue

        # Resize for speed
        h, w = frame.shape[:2]
        scale = config.PROCESSING_WIDTH / w
        resized = cv2.resize(frame, (config.PROCESSING_WIDTH, int(h * scale)))

        faces = app.get(resized)
        now = time.time()

        display = frame.copy()

        for face in faces:
            emb = face.embedding / np.linalg.norm(face.embedding)
            sims = np.dot(known_matrix, emb)
            best_idx = int(np.argmax(sims))
            best_sim = sims[best_idx]

            # Scale bbox back to original frame size
            box = (face.bbox / scale).astype(int)

            if best_sim >= config.MATCH_THRESHOLD:
                name = known_names[best_idx]
                label = f"{name} ({best_sim:.2f})"
                draw_box(display, box, label, color=(0, 255, 0))

                last = cooldowns.get(name, 0)
                if now - last >= config.COOLDOWN_SECONDS:
                    cooldowns[name] = now
                    face.bbox = box
                    save_match(frame, face, name, best_sim, config.MATCHES_DIR)
            else:
                # Unknown face — red box
                draw_box(display, box, f"? ({best_sim:.2f})", color=(0, 0, 255))

        cv2.imshow("Face Recognition", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break

        # Indicate activity
        if frame_count % 90 == 0:
            print(f"  [PROCESS] Processed frame #{frame_count}, detected {len(faces)} face(s)")

    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Real-time face recognition from live streams")
    parser.add_argument("--url", type=str, default=config.STREAM_URL, help="Stream URL")
    parser.add_argument("--known", type=str, default=config.KNOWN_FACES_DIR, help="Known faces directory")
    args = parser.parse_args()

    if not args.url:
        print("ERROR: No stream URL provided. Use --url or set STREAM_URL in config.py")
        sys.exit(1)

    print("Initializing face analysis model...")
    import insightface

    app = insightface.app.FaceAnalysis(
        name="buffalo_l",
        providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=config.DET_SIZE)

    print(f"Loading known faces from {args.known}...")
    embeddings = load_known_faces(args.known, app)
    if not embeddings:
        print("ERROR: No known faces loaded. Add photos to the known_faces/ directory.")
        sys.exit(1)

    known_names = list(embeddings.keys())
    known_matrix = np.stack(list(embeddings.values()))
    print(f"Loaded {len(known_names)} known face(s): {', '.join(known_names)}")

    # Shared state
    frame_slot = [None]
    lock = threading.Lock()
    stop_event = threading.Event()

    def signal_handler(sig, _):
        print("\nShutting down...")
        stop_event.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Pick capture method based on URL scheme
    is_ws = args.url.startswith("ws://") or args.url.startswith("wss://")
    capture_fn = capture_thread_ws if is_ws else capture_thread_cv
    capture = threading.Thread(
        target=capture_fn, args=(args.url, frame_slot, lock, stop_event), daemon=True
    )
    capture.start()

    print(f"Monitoring stream: {args.url}")
    print(f"Matches will be saved to: {config.MATCHES_DIR}")
    print("Press Ctrl+C to stop.\n")

    try:
        process_loop(frame_slot, lock, known_names, known_matrix, app, stop_event)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        capture.join(timeout=5)
        print("Done.")


if __name__ == "__main__":
    main()
