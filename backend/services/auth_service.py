"""User management, bcrypt password hashing, JWT issuance/validation, and token revocation."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
import uuid

import bcrypt
import jwt

logger = logging.getLogger(__name__)

DEFAULT_AUTH_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "auth.sqlite3"
DEFAULT_JWT_EXPIRATION_MINUTES = 60
DEFAULT_BCRYPT_ROUNDS = 12
JWT_ALGORITHM = "HS256"

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{3,40}$")


class AuthError(Exception):
    """Base authentication error."""

    http_status: int = 401


class UserAlreadyExistsError(AuthError):
    """Raised when registering an existing username or email."""

    http_status = 409


class InvalidCredentialsError(AuthError):
    """Raised when login credentials do not match."""

    http_status = 401


class InvalidTokenError(AuthError):
    """Raised when a JWT is missing, malformed, expired, or revoked."""

    http_status = 401


class PasswordValidationError(AuthError):
    """Raised when registration fields violate security constraints."""

    http_status = 400


@dataclass(frozen=True)
class AuthenticatedUser:
    """Safe user profile attached to authenticated requests (never contains password hash)."""

    user_id: str
    username: str
    email: str
    created_at: str


@dataclass(frozen=True)
class AuthTokenResult:
    """Issued JWT token bundle returned on register/login."""

    access_token: str
    token_type: str
    expires_in: int
    user: AuthenticatedUser


class AuthService:
    """Thread-safe SQLite-backed user store with bcrypt hashing and HS256 JWT revocation."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        jwt_secret: str | None = None,
        token_expiration_minutes: int | None = None,
        bcrypt_rounds: int = DEFAULT_BCRYPT_ROUNDS,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_AUTH_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.bcrypt_rounds = max(4, min(14, bcrypt_rounds))

        raw_exp = (
            token_expiration_minutes
            if token_expiration_minutes is not None
            else int(os.getenv("JWT_EXPIRATION_MINUTES", str(DEFAULT_JWT_EXPIRATION_MINUTES)))
        )
        self.token_expiration_minutes = max(1, raw_exp)

        env_secret = (jwt_secret if jwt_secret is not None else os.getenv("JWT_SECRET_KEY", "")).strip()
        if env_secret and env_secret != "change_me_to_a_long_random_secret_key":
            self._jwt_secret = env_secret
        else:
            # Generate a strong per-instance secret if none configured (warn in logs)
            self._jwt_secret = self._load_or_create_local_secret()

        self._lock = threading.RLock()
        self._init_db()

    def _load_or_create_local_secret(self) -> str:
        """Persist a locally generated dev secret alongside auth.sqlite3 so dev restarts keep sessions valid."""
        secret_file = self.db_path.parent / ".jwt_secret.local"
        try:
            if secret_file.exists():
                existing = secret_file.read_text(encoding="utf-8").strip()
                if len(existing) >= 32:
                    return existing
            generated = secrets.token_urlsafe(48)
            secret_file.write_text(generated, encoding="utf-8")
            logger.warning(
                "JWT_SECRET_KEY is not set; generated a local secret file for development. "
                "Always set JWT_SECRET_KEY explicitly in production."
            )
            return generated
        except OSError:
            return secrets.token_urlsafe(48)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    expires_at INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def hash_password(self, password: str) -> str:
        """Hash a plaintext password using bcrypt with per-password random salt."""
        pwd_bytes = password.encode("utf-8")
        if len(pwd_bytes) > 72:
            raise PasswordValidationError("Password cannot exceed 72 bytes.")
        hashed = bcrypt.hashpw(pwd_bytes, bcrypt.gensalt(rounds=self.bcrypt_rounds))
        return hashed.decode("utf-8")

    @staticmethod
    def verify_password(password: str, password_hash: str) -> bool:
        """Verify plaintext password against stored bcrypt hash."""
        try:
            return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
        except ValueError:
            return False

    def _validate_registration(self, username: str, email: str, password: str) -> tuple[str, str]:
        clean_user = (username or "").strip()
        clean_email = (email or "").strip().lower()

        if not _USERNAME_RE.match(clean_user):
            raise PasswordValidationError(
                "Username must be 3-40 characters using letters, numbers, '.', '_', or '-'."
            )
        if not _EMAIL_RE.match(clean_email):
            raise PasswordValidationError("Please enter a valid email address.")
        if not password or len(password) < 8:
            raise PasswordValidationError("Password must be at least 8 characters long.")
        if len(password.encode("utf-8")) > 72:
            raise PasswordValidationError("Password cannot exceed 72 bytes.")
        return clean_user, clean_email

    def issue_token(self, user: AuthenticatedUser) -> AuthTokenResult:
        """Issue a signed HS256 JWT with unique jti and expiration."""
        now = datetime.now(timezone.utc)
        exp = now + timedelta(minutes=self.token_expiration_minutes)
        payload = {
            "sub": user.user_id,
            "username": user.username,
            "email": user.email,
            "jti": uuid.uuid4().hex,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        token = jwt.encode(payload, self._jwt_secret, algorithm=JWT_ALGORITHM)
        return AuthTokenResult(
            access_token=token,
            token_type="bearer",
            expires_in=self.token_expiration_minutes * 60,
            user=user,
        )

    def register_user(self, username: str, email: str, password: str) -> AuthTokenResult:
        """Create a new user with bcrypt-hashed password and return an access token."""
        clean_user, clean_email = self._validate_registration(username, email, password)
        password_hash = self.hash_password(password)
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        created_at = datetime.now(timezone.utc).isoformat()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT user_id FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
                (clean_user, clean_email),
            ).fetchone()
            if existing is not None:
                raise UserAlreadyExistsError(
                    "An account with this username or email already exists."
                )

            conn.execute(
                """
                INSERT INTO users (user_id, username, email, password_hash, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                (user_id, clean_user, clean_email, password_hash, created_at),
            )
            conn.commit()

        user = AuthenticatedUser(
            user_id=user_id,
            username=clean_user,
            email=clean_email,
            created_at=created_at,
        )
        return self.issue_token(user)

    def authenticate_user(self, identifier: str, password: str) -> AuthTokenResult:
        """Verify username/email and bcrypt password, returning a fresh JWT."""
        clean_id = (identifier or "").strip()
        if not clean_id or not password:
            raise InvalidCredentialsError("Username/email and password are required.")

        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, username, email, password_hash, created_at, is_active
                FROM users
                WHERE LOWER(email) = LOWER(?) OR LOWER(username) = LOWER(?)
                """,
                (clean_id, clean_id),
            ).fetchone()

        if row is None or not row["is_active"]:
            raise InvalidCredentialsError("Invalid username/email or password.")

        if not self.verify_password(password, row["password_hash"]):
            raise InvalidCredentialsError("Invalid username/email or password.")

        user = AuthenticatedUser(
            user_id=row["user_id"],
            username=row["username"],
            email=row["email"],
            created_at=row["created_at"],
        )
        return self.issue_token(user)

    def verify_token(self, token: str) -> tuple[AuthenticatedUser, dict]:
        """Validate JWT signature, expiry, revocation status, and user existence."""
        if not token or not token.strip():
            raise InvalidTokenError("Authentication token is missing.")

        try:
            payload = jwt.decode(
                token.strip(),
                self._jwt_secret,
                algorithms=[JWT_ALGORITHM],
                options={"require": ["sub", "exp", "jti"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise InvalidTokenError("Session expired. Please log in again.") from exc
        except jwt.InvalidTokenError as exc:
            raise InvalidTokenError("Invalid authentication token.") from exc

        jti = str(payload.get("jti", ""))
        user_id = str(payload.get("sub", ""))

        with self._lock, self._connect() as conn:
            revoked = conn.execute(
                "SELECT jti FROM revoked_tokens WHERE jti = ?",
                (jti,),
            ).fetchone()
            if revoked is not None:
                raise InvalidTokenError("Token has been logged out. Please log in again.")

            row = conn.execute(
                """
                SELECT user_id, username, email, created_at, is_active
                FROM users WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

        if row is None or not row["is_active"]:
            raise InvalidTokenError("Authenticated user account is no longer active.")

        return (
            AuthenticatedUser(
                user_id=row["user_id"],
                username=row["username"],
                email=row["email"],
                created_at=row["created_at"],
            ),
            payload,
        )

    def revoke_token(self, token: str) -> None:
        """Persist token jti in revoked_tokens table and prune already-expired entries."""
        _, payload = self.verify_token(token)
        jti = str(payload["jti"])
        exp_ts = int(payload["exp"])
        now_ts = int(time.time())

        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO revoked_tokens (jti, expires_at) VALUES (?, ?)",
                (jti, exp_ts),
            )
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now_ts,))
            conn.commit()

    def get_status(self) -> dict[str, object]:
        """Return safe auth database diagnostics without exposing user data."""
        try:
            with self._lock, self._connect() as conn:
                user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            return {
                "status": "ready",
                "registered_users": int(user_count),
                "token_expiration_minutes": self.token_expiration_minutes,
            }
        except Exception as exc:
            logger.error("Auth store status check failed: %s", exc)
            return {
                "status": "unavailable",
                "registered_users": 0,
                "token_expiration_minutes": self.token_expiration_minutes,
            }
