"""Make the mounted journal writable, then start the app as its service user."""

import hashlib
import os
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class BootstrapHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        ready = self.path == "/healthz"
        body = b"Ready for deployment files" if ready else b"Vocal Journal is being set up."
        self.send_response(200 if ready else 503)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def prepare_mounted_model(model_dir):
    source = Path(__file__).resolve().parent.parent / "saved_models" / "wav2vec2_final_model"
    for filename in ("config.json", "preprocessor_config.json"):
        shutil.copyfile(source / filename, model_dir / filename)
    checkpoint = model_dir / "model.safetensors"
    if expected := os.environ.get("VOCAL_JOURNAL_CHECKPOINT_SHA256"):
        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise RuntimeError("Mounted checkpoint failed the SHA-256 check.")
    return checkpoint


if __name__ == "__main__":
    if os.environ.get("VOCAL_JOURNAL_BOOTSTRAP") == "1":
        with ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8765"))), BootstrapHandler) as server:
            print("Ready for the model and journal uploads.", flush=True)
            server.serve_forever()
        sys.exit(0)

    checkpoint = None
    if mounted_model := os.environ.get("VOCAL_JOURNAL_MODEL_DIR"):
        checkpoint = prepare_mounted_model(Path(mounted_model))
    if os.getuid() == 0:
        uid = gid = 10001
        database = Path(os.environ["VOCAL_JOURNAL_DATABASE"])
        database.parent.mkdir(parents=True, exist_ok=True)
        os.chown(database.parent, uid, gid)
        if database.is_file():
            os.chown(database, uid, gid)
        if checkpoint:
            os.chown(checkpoint, uid, gid)
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
    os.execv(sys.executable, [sys.executable, "frontend/app.py", *sys.argv[1:]])
