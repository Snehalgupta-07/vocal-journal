"""SQLite storage for local accounts, sessions, and voice check-ins."""

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone


SESSION_SECONDS = 7 * 24 * 60 * 60
MODEL_NAME = "Fine-tuned Wav2Vec 2.0"


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024**2)


def session_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Journal:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL, password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY, expires INTEGER NOT NULL,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS recordings (
                    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                    created_at TEXT NOT NULL, duration REAL NOT NULL,
                    emotion TEXT NOT NULL, scores TEXT NOT NULL, model TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '', audio BLOB
                );
                CREATE INDEX IF NOT EXISTS recordings_user ON recordings(user_id, id DESC);
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def authenticate(self, username, password, register, previous_token):
        if not isinstance(username, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{3,32}", username.strip()):
            raise ValueError("Use 3–32 letters, numbers, dots, underscores or hyphens for your username.")
        if not isinstance(password, str) or not 8 <= len(password) <= 128:
            raise ValueError("Use a password between 8 and 128 characters.")
        username = username.strip().lower()
        with self.connect() as conn:
            if register:
                salt = secrets.token_bytes(16)
                key = password_hash(password, salt)
                try:
                    user_id = conn.execute(
                        "INSERT INTO users(username, salt, password_hash) VALUES (?, ?, ?)",
                        (username, salt, key),
                    ).lastrowid
                except sqlite3.IntegrityError:
                    raise ValueError("That username is already in use.") from None
            else:
                user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
                key = password_hash(password, user["salt"] if user else bytes(16))
                if not hmac.compare_digest(key, user["password_hash"] if user else bytes(len(key))) or not user:
                    raise PermissionError("Incorrect username or password.")
                user_id = user["id"]
            token = secrets.token_urlsafe(32)
            now = int(time.time())
            conn.execute("DELETE FROM sessions WHERE expires <= ? OR token_hash = ?", (now, session_hash(previous_token)))
            conn.execute("INSERT INTO sessions VALUES (?, ?, ?)", (session_hash(token), now + SESSION_SECONDS, user_id))
            return {"id": user_id, "username": username}, token

    def user(self, token):
        if not token:
            return None
        with self.connect() as conn:
            row = conn.execute("""
                SELECT users.id, username FROM users JOIN sessions ON users.id = sessions.user_id
                WHERE token_hash = ? AND expires > ?
            """, (session_hash(token), int(time.time()))).fetchone()
            return dict(row) if row else None

    def sign_out(self, token):
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (session_hash(token),))

    def add(self, user_id, duration, scores, audio):
        created_at = datetime.now(timezone.utc).isoformat()
        emotion = max(scores, key=scores.get)
        with self.connect() as conn:
            return conn.execute("""
                INSERT INTO recordings(user_id, created_at, duration, emotion, scores, model, audio)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (user_id, created_at, duration, emotion, json.dumps(scores), MODEL_NAME, audio)).lastrowid

    def list(self, user_id):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT id, created_at, duration, emotion, scores, model, note, audio IS NOT NULL AS has_audio
                FROM recordings WHERE user_id = ? ORDER BY id DESC
            """, (user_id,)).fetchall()
            return [dict(row, scores=json.loads(row["scores"])) for row in rows]

    def audio(self, user_id, recording_id):
        with self.connect() as conn:
            row = conn.execute("SELECT audio FROM recordings WHERE user_id = ? AND id = ?",
                               (user_id, recording_id)).fetchone()
            return row["audio"] if row else None

    def update_note(self, user_id, recording_id, note):
        if not isinstance(note, str) or len(note) > 500:
            raise ValueError("Notes can be up to 500 characters.")
        with self.connect() as conn:
            return conn.execute("UPDATE recordings SET note = ? WHERE user_id = ? AND id = ?",
                                (note.strip(), user_id, recording_id)).rowcount

    def delete(self, user_id, recording_id):
        with self.connect() as conn:
            return conn.execute("DELETE FROM recordings WHERE user_id = ? AND id = ?",
                                (user_id, recording_id)).rowcount
