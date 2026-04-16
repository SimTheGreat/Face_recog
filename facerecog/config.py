# Stream URL — YouTube live, RTMP, RTSP, HLS, or any ffmpeg-compatible URL
STREAM_URL = ""

# Folder containing known face photos (filename = person name, e.g. John_Doe.jpg)
KNOWN_FACES_DIR = "./known_faces/"

# Output folder for match screenshots and log
MATCHES_DIR = "./matches/"

# Cosine similarity threshold (higher = stricter, 0.4 is a good default)
MATCH_THRESHOLD = 0.4

# Process every Nth frame (higher = faster but may miss brief appearances)
PROCESS_EVERY_N = 3

# Resize frame width for detection (smaller = faster, 640 is a good balance)
PROCESSING_WIDTH = 640

# Suppress duplicate matches for the same person within this many seconds
COOLDOWN_SECONDS = 30

# insightface detection input size
DET_SIZE = (640, 640)

# Save screenshot on match
SAVE_SCREENSHOTS = True
