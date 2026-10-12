"""Set a password for a user in the LOCAL development auth file.

Run it yourself; the password is read with getpass, so it is never echoed to
the terminal, never stored in shell history and never passed as an argument.

    .venv/bin/python tools/set_local_password.py testteacher

The file is the one this checkout's settings point at (AUTH_USERS_FILE in
.env), asked of the app rather than guessed -- guessing it wrote a password
into a file the server never reads. Production reads its own file on dmlbeast
and is untouched.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from getpass import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.auth import hash_password  # noqa: E402
from app.config import load_settings  # noqa: E402

USERS_FILE = Path(load_settings().auth_users_file)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        print(f"Filen for dette checkout: {USERS_FILE}")
        return 2
    username = sys.argv[1]

    if not USERS_FILE.exists():
        print(f"Findes ikke: {USERS_FILE}")
        return 1
    users = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    match = next((u for u in users if u.get("username") == username), None)
    if match is None:
        names = ", ".join(sorted(str(u.get("username")) for u in users))
        print(f"Ingen bruger ved navn {username!r}. Findes: {names}")
        return 1

    first = getpass(f"Ny lokal adgangskode for {username}: ")
    if len(first) < 8:
        print("Mindst 8 tegn.")
        return 1
    if first != getpass("Gentag: "):
        print("De to indtastninger var ikke ens.")
        return 1

    match.pop("password", None)  # drop any plaintext left from an older file
    match["password_hash"] = hash_password(first)

    backup = USERS_FILE.with_suffix(".json.bak")
    backup.write_text(USERS_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    fd, tmp = tempfile.mkstemp(dir=str(USERS_FILE.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)
    os.chmod(tmp, USERS_FILE.stat().st_mode & 0o777)
    os.replace(tmp, USERS_FILE)

    print(f"Sat. Sikkerhedskopi: {backup}")
    print("Serveren læser filen ved hvert login — ingen genstart nødvendig.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
