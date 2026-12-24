"""
Who is asking, and what they may see.

RAG_TOKENS maps a bearer token to a user:

    user@example.com:sha256-of-token,other@example.com:sha256-of-token

data/acl_store.json maps that user to an access level. The caller supplies
neither. With no tokens configured, or a user missing from the store, the
request is refused.

Create a token:
    python -m app.auth bob@acme.com
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.models import AccessLevel

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class User:
    identity: str
    access_level: AccessLevel
    can_manage_documents: bool = False

    def can_see(self, level: AccessLevel) -> bool:
        return AccessLevel.numeric(level) <= AccessLevel.numeric(self.access_level)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def load_tokens(raw: Optional[str] = None) -> List[Tuple[str, str]]:
    """Parse RAG_TOKENS. A malformed entry raises rather than being skipped."""
    raw = os.getenv("RAG_TOKENS", "") if raw is None else raw
    tokens = []
    for entry in filter(None, (e.strip() for e in raw.split(","))):
        identity, _, digest = entry.rpartition(":")
        if not identity or len(digest) != 64 or set(digest.lower()) - set("0123456789abcdef"):
            raise ValueError("RAG_TOKENS entries must look like user@example.com:sha256")
        tokens.append((digest.lower(), identity))
    return tokens


def lookup_user(identity: str) -> Optional[User]:
    """Read the ACL store on each request, so a removed user loses access at once."""
    path = Path(os.getenv("ACL_STORE_PATH", "data/acl_store.json"))
    record = json.loads(path.read_text(encoding="utf-8"))["users"].get(identity)
    if record is None:
        return None
    return User(
        identity=identity,
        access_level=AccessLevel(record["access_level"]),
        can_manage_documents=record.get("can_manage_documents") is True,
    )


def current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> User:
    if credentials:
        digest = hash_token(credentials.credentials)
        for expected, identity in load_tokens():
            if hmac.compare_digest(digest, expected):
                user = lookup_user(identity)
                if user is None:
                    raise HTTPException(status_code=403, detail="This user has no access level.")
                return user
    raise HTTPException(
        status_code=401,
        detail="A valid bearer token is required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def document_manager(user: User = Depends(current_user)) -> User:
    if not user.can_manage_documents:
        raise HTTPException(status_code=403, detail="You cannot manage documents.")
    return user


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m app.auth <user>")
    if lookup_user(sys.argv[1]) is None:
        sys.exit(f"'{sys.argv[1]}' is not in the ACL store.")
    token = secrets.token_urlsafe(32)
    print(f"Token (shown once): {token}")
    print(f"RAG_TOKENS entry: {sys.argv[1]}:{hash_token(token)}")


if __name__ == "__main__":
    main()
