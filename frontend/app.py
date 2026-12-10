"""Serve the microphone interface and run the project's saved classifier locally."""

import argparse
import io
import json
import os
import re
import threading
import time
import wave
from collections import deque
from contextlib import contextmanager, nullcontext
from functools import partial
from http.cookies import SimpleCookie, CookieError
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from journal import Journal, SESSION_SECONDS


ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("VOCAL_JOURNAL_MODEL_DIR", ROOT.parent / "saved_models" / "wav2vec2_final_model"))
RATE = 16_000
MAX_SAMPLES = 5 * RATE
COOKIE = "vocal_journal_session"


class BusyError(Exception):
    pass


class PublicBudget:
    def __init__(self, per_minute, concurrent):
        self.per_minute = per_minute
        self.recent = deque()
        self.lock = threading.Lock()
        self.workers = threading.BoundedSemaphore(concurrent)

    @contextmanager
    def reserve(self):
        if not self.workers.acquire(blocking=False):
            raise BusyError
        try:
            with self.lock:
                now = time.monotonic()
                while self.recent and self.recent[0] <= now - 60:
                    self.recent.popleft()
                if len(self.recent) >= self.per_minute:
                    raise BusyError
                self.recent.append(now)
            yield
        finally:
            self.workers.release()


def benchmark():
    results = ROOT.parent / "results"
    sources = [
        ("Fine-tuned Wav2Vec 2.0", "wav2vec2_results/wav2vec2_metrics.json", 1),
        ("MFCC + RBF-SVM", "svm_results/svm_metrics.json", 1),
        ("LAION CLAP", "clap_results/zeroshot_metrics.json", 100),
    ]
    models = []
    for name, source, scale in sources:
        data = json.loads((results / source).read_text(encoding="utf-8"))
        metrics = {key: round(data[key] * scale, 2) for key in ("accuracy", "macro_f1", "weighted_f1")}
        classes = {label: round(values["f1_score"] * scale, 2)
                   for label, values in data["per_class_metrics"].items()}
        models.append({"name": name, "metrics": metrics, "per_class_f1": classes})
    support = {label: values["support"] for label, values in data["per_class_metrics"].items()}
    return {"models": models, "support": support, "test_count": sum(support.values())}


class Classifier:
    def __init__(self):
        self.extract = AutoFeatureExtractor.from_pretrained(MODEL, local_files_only=True)
        self.model, info = AutoModelForAudioClassification.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True, output_loading_info=True,
            low_cpu_mem_usage=os.environ.get("VOCAL_JOURNAL_LOW_MEMORY") == "1",
        )
        if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
            raise RuntimeError("The checkpoint and classifier architecture do not match.")
        self.model.eval()
        self.lock = threading.Lock()

    def predict(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if samples.std() < 0.0003:
            raise ValueError("The recording is too quiet. Move closer to the microphone and try again.")
        with self.lock, torch.inference_mode():
            inputs = self.extract(samples, sampling_rate=RATE, return_tensors="pt")
            scores = self.model(**inputs).logits[0].softmax(dim=-1).tolist()
        return {"scores": {self.model.config.id2label[i]: score for i, score in enumerate(scores)}}


class Handler(SimpleHTTPRequestHandler):
    def send_data(self, status, data, content_type, cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if cookie is not None:
            age = SESSION_SECONDS if cookie else 0
            secure = "; Secure" if self.server.public_origin else ""
            self.send_header("Set-Cookie", f"{COOKIE}={cookie}; Path=/; Max-Age={age}; HttpOnly; SameSite=Strict{secure}")
        self.end_headers()
        self.wfile.write(data)

    def reply(self, status, payload, cookie=None):
        self.send_data(status, json.dumps(payload).encode(), "application/json", cookie)

    def token(self):
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
        except CookieError:
            return ""
        return cookie.value if cookie else ""

    def read_body(self, content_type, minimum, maximum, message):
        if self.headers.get_content_type() != content_type:
            raise ValueError(message)
        size = int(self.headers.get("Content-Length", "0"))
        if not minimum <= size <= maximum or self.headers.get("Transfer-Encoding"):
            raise ValueError(message)
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError("The request was incomplete. Try again.")
        return body

    def read_json(self):
        body = self.read_body("application/json", 2, 8192, "Expected a JSON request.")
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/healthz":
            return self.reply(200, {"ok": True})
        if path.startswith("/api/"):
            return self.api()
        if self.headers.get("Host") not in self.server.hosts:
            return self.reply(403, {"error": "Open Vocal Journal at its configured URL."})
        super().do_GET()

    def end_headers(self):
        if self.server.public_origin:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("Permissions-Policy", "microphone=(self)")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            )
        super().end_headers()

    def do_POST(self):
        self.api()

    do_PATCH = do_POST
    do_DELETE = do_POST

    def api(self):
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in self.server.hosts or (origin and origin not in self.server.origins):
            return self.reply(403, {"error": "Open Vocal Journal at its configured URL."})
        if self.server.public_origin and self.command != "GET" and origin != self.server.public_origin:
            return self.reply(403, {"error": "Open Vocal Journal directly to update your journal."})
        if self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}:
            return self.reply(403, {"error": "Open Vocal Journal directly in its own tab."})
        try:
            self.route(urlsplit(self.path).path, self.command)
        except ValueError as exc:
            self.reply(422, {"error": str(exc)})
        except PermissionError as exc:
            self.reply(401, {"error": str(exc)})
        except BusyError:
            self.reply(429, {"error": "The service is busy. Wait a moment and try again."})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self.log_error("Request failed: %s", exc)
            self.reply(500, {"error": "Vocal Journal could not complete the request. Try again."})

    def route(self, path, method):
        journal = self.server.journal
        token = self.token()
        if method == "GET" and path == "/api/benchmark":
            return self.reply(200, self.server.benchmark)
        if method == "POST" and path in {"/api/register", "/api/login"}:
            data = self.read_json()
            with self.server.auth_budget():
                user, token = journal.authenticate(data.get("username"), data.get("password"), path.endswith("register"), token)
            return self.reply(200, {"user": user}, cookie=token)
        if method == "POST" and path == "/api/logout":
            journal.sign_out(token)
            return self.reply(200, {"user": None}, cookie="")
        user = journal.user(token)
        if method == "GET" and path == "/api/session":
            return self.reply(200, {"user": user, "hosted": bool(self.server.public_origin)})
        if method == "POST" and path == "/api/analyze":
            pcm = self.read_body("application/octet-stream", RATE, MAX_SAMPLES * 2,
                                 "Record between half a second and five seconds of speech.")
            if len(pcm) % 2:
                raise ValueError("Expected mono 16 kHz PCM audio.")
            with self.server.model_budget():
                result = self.server.classifier.predict(pcm)
            if user is None or journal.user(token) != user:
                return self.reply(200, result)
            audio = pcm if self.headers.get("X-Keep-Audio") == "1" else None
            result["id"] = journal.add(user["id"], len(pcm) / (RATE * 2), result["scores"], audio)
            return self.reply(201, result)
        if user is None:
            raise PermissionError("Sign in to access your voice journal.")
        user_id = user["id"]
        if method == "GET" and path == "/api/recordings":
            return self.reply(200, {"recordings": journal.list(user_id)})
        match = re.fullmatch(r"/api/recordings/([0-9]{1,18})(/audio)?", path)
        if match:
            recording_id = int(match[1])
            if method == "GET" and match[2]:
                if audio := journal.audio(user_id, recording_id):
                    output = io.BytesIO()
                    with wave.open(output, "wb") as wav:
                        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                        wav.writeframes(audio)
                    return self.send_data(200, output.getvalue(), "audio/wav")
            if not match[2] and method == "PATCH":
                if journal.update_note(user_id, recording_id, self.read_json().get("note")):
                    return self.reply(200, {"updated": True})
            if not match[2] and method == "DELETE":
                if journal.delete(user_id, recording_id):
                    return self.reply(200, {"deleted": True})
        self.reply(404, {"error": "This item could not be found."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("VOCAL_JOURNAL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "8765"))
    parser.add_argument("--database", type=Path, default=os.environ.get(
        "VOCAL_JOURNAL_DATABASE", ROOT / "data" / "vocal_journal.sqlite3"
    ))
    railway_domain = os.environ.get("RAILWAY_PUBLIC_DOMAIN")
    configured_origin = os.environ.get("VOCAL_JOURNAL_ORIGIN") or (
        f"https://{railway_domain}" if railway_domain else None
    )
    parser.add_argument("--public-origin", default=configured_origin)
    args = parser.parse_args()
    if args.public_origin and not re.fullmatch(r"https://[a-z0-9.-]+(?::[0-9]{1,5})?", args.public_origin):
        parser.error("--public-origin must be an HTTPS origin without a path.")
    if args.host != "127.0.0.1" and not args.public_origin:
        parser.error("A public HTTPS origin is required when binding outside localhost.")
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    with ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(ROOT / "dist"))) as server:
        server.public_origin = args.public_origin
        server.hosts = (
            {urlsplit(args.public_origin).netloc} if args.public_origin else
            {f"{host}:{server.server_port}" for host in ("localhost", "127.0.0.1")}
        )
        server.origins = {args.public_origin} if args.public_origin else {f"http://{host}" for host in server.hosts}
        server.auth_budget = PublicBudget(per_minute=24, concurrent=2).reserve if args.public_origin else nullcontext
        server.model_budget = PublicBudget(per_minute=60, concurrent=2).reserve if args.public_origin else nullcontext
        server.classifier = Classifier()
        server.journal = Journal(args.database)
        server.benchmark = benchmark()
        url = args.public_origin or f"http://localhost:{server.server_port}"
        print(f"Vocal Journal is ready at {url}", flush=True)
        server.serve_forever()
