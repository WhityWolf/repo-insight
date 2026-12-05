"""
Participant accounts for the web app: who can log in and which loaded repos
each one may use. Stored in Postgres `webapp.users` (same DATABASE_URL and
`webapp` schema as votes/repos, so accounts survive redeploys). Passwords are
hashed with scrypt (stdlib, no extra dependency).

Students only see and chat about the repos in their `repos` list; admins see
the whole library and are the only ones who can analyse, update or delete
repos.

CLI (run from the repo root, or inside the container: `docker exec -it app python -m app.users ...`):

    python -m app.users import alunos_sigaa.csv   # create/update students from the SIGAA export
    python -m app.users add <login> --name "..." [--matricula N] --repo owner/repo [--repo ...] [--admin] [--password ...]
    python -m app.users repos <login> owner/repo [...]      # replace a user's repo list
    python -m app.users password <login> [--password ...]   # reset to the matrícula (or random) + change on login
    python -m app.users delete <login>
    python -m app.users list

Students start with their matrícula as password and must choose a new one
on first login (`must_change_password`; main.py blocks everything else until
then). Accounts without a matrícula get a random temporary password, printed
once, with the same first-login change. `--password` sets a final password.
"""
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "repo_insight"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import argparse
import csv
import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from typing import Optional

import psycopg

import config
from app.slugs import slug_for

_DDL = """
CREATE SCHEMA IF NOT EXISTS webapp;
CREATE TABLE IF NOT EXISTS webapp.users (
    username TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    matricula TEXT,
    email TEXT,
    github TEXT,
    repos TEXT[] NOT NULL DEFAULT '{}',
    is_admin BOOLEAN NOT NULL DEFAULT false,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Anonymous code recorded with each vote instead of the login (app/votes.py).
ALTER TABLE webapp.users ADD COLUMN IF NOT EXISTS participant_id TEXT UNIQUE;
UPDATE webapp.users SET participant_id = 'p-' || substr(md5(random()::text || username), 1, 8)
    WHERE participant_id IS NULL;
-- Set for initial/reset passwords: the user must pick a new one before using the app.
ALTER TABLE webapp.users ADD COLUMN IF NOT EXISTS must_change_password BOOLEAN NOT NULL DEFAULT false;
"""

MIN_PASSWORD_LENGTH = 8

_SCRYPT = {"n": 2**14, "r": 8, "p": 1}
_PASSWORD_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o, 1/l/i — passwords get read aloud/retyped


def new_password(length: int = 10) -> str:
    return "".join(secrets.choice(_PASSWORD_ALPHABET) for _ in range(length))


@dataclass
class User:
    username: str
    name: str = ""
    repos: list[str] = field(default_factory=list)  # slugs
    is_admin: bool = False
    participant_id: str = ""  # anonymous code stored with votes, never shown in the UI
    must_change_password: bool = False

    def can_use(self, slug: str) -> bool:
        return self.is_admin or slug in self.repos

    def public(self) -> dict:
        return {"username": self.username, "name": self.name, "is_admin": self.is_admin,
                "must_change_password": self.must_change_password}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt, digest = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    return hmac.compare_digest(candidate.hex(), digest)


# Burned on unknown logins so a wrong username takes as long as a wrong password.
_DUMMY_HASH = hash_password(secrets.token_hex(8))


def _db():
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    conn.execute(_DDL)
    return conn


_USER_COLS = "username, name, repos, is_admin, participant_id, must_change_password"


def _row_to_user(row) -> User:
    username, name, repos, is_admin, participant_id, must_change = row
    return User(username=username, name=name or "", repos=list(repos or []), is_admin=bool(is_admin),
                participant_id=participant_id or "", must_change_password=bool(must_change))


def get_user(username: str) -> Optional[User]:
    with _db() as conn:
        row = conn.execute(
            f"SELECT {_USER_COLS} FROM webapp.users WHERE username = %s", (username,)
        ).fetchone()
    return _row_to_user(row) if row else None


def authenticate(login: str, password: str) -> Optional[User]:
    """Accepts the login name or the matrícula."""
    login = login.strip().lower()
    with _db() as conn:
        row = conn.execute(
            f"SELECT {_USER_COLS}, password_hash FROM webapp.users "
            "WHERE username = %s OR matricula = %s ORDER BY username = %s DESC LIMIT 1",
            (login, login, login),
        ).fetchone()
    if row is None:
        verify_password(password, _DUMMY_HASH)
        return None
    if not verify_password(password, row[6]):
        return None
    return _row_to_user(row[:6])


def change_password(username: str, current: str, new: str) -> str:
    """Returns "" on success, otherwise the reason (shown to the user)."""
    with _db() as conn:
        row = conn.execute(
            "SELECT password_hash, matricula FROM webapp.users WHERE username = %s", (username,)
        ).fetchone()
        if row is None or not verify_password(current, row[0]):
            return "A senha atual está incorreta."
        if len(new) < MIN_PASSWORD_LENGTH:
            return f"A nova senha precisa ter pelo menos {MIN_PASSWORD_LENGTH} caracteres."
        if new == current:
            return "A nova senha precisa ser diferente da atual."
        if new.strip().lower() in {username.lower(), (row[1] or "").lower()}:
            return "A nova senha não pode ser o seu usuário nem a sua matrícula."
        conn.execute(
            "UPDATE webapp.users SET password_hash = %s, must_change_password = false WHERE username = %s",
            (hash_password(new), username),
        )
    return ""


def upsert_user(username: str, *, name: str = "", repos: Optional[list[str]] = None, is_admin: Optional[bool] = None,
                matricula: Optional[str] = None, email: Optional[str] = None, github: Optional[str] = None,
                password: Optional[str] = None, must_change: Optional[bool] = None) -> Optional[str]:
    """Creates the user, or updates the given fields of an existing one.
    Returns the password when one was set (random for a new user unless given;
    a new user created without one must change it on first login)."""
    username = username.strip().lower()
    with _db() as conn:
        exists = conn.execute("SELECT 1 FROM webapp.users WHERE username = %s", (username,)).fetchone()
        if not exists:
            if must_change is None:
                must_change = not password
            password = password or new_password()
            conn.execute(
                "INSERT INTO webapp.users (username, name, matricula, email, github, repos, is_admin, password_hash, "
                "participant_id, must_change_password) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (username, name, matricula, email, github, repos or [], bool(is_admin), hash_password(password),
                 f"p-{secrets.token_hex(4)}", must_change),
            )
            return password
        updates = {"name": name or None, "matricula": matricula, "email": email, "github": github,
                   "repos": repos, "is_admin": is_admin, "must_change_password": must_change,
                   "password_hash": hash_password(password) if password else None}
        updates = {k: v for k, v in updates.items() if v is not None}
        if updates:
            conn.execute(
                f"UPDATE webapp.users SET {', '.join(f'{k} = %s' for k in updates)} WHERE username = %s",
                (*updates.values(), username),
            )
        return password


def delete_user(username: str) -> bool:
    with _db() as conn:
        return conn.execute("DELETE FROM webapp.users WHERE username = %s", (username.lower(),)).rowcount > 0


def list_users() -> list[tuple]:
    with _db() as conn:
        return conn.execute(
            "SELECT username, name, matricula, repos, is_admin, participant_id FROM webapp.users "
            "ORDER BY is_admin DESC, name"
        ).fetchall()


# ---------------------------------------------------------------------------
# CLI


def _loaded_slugs() -> Optional[set[str]]:
    try:
        with _db() as conn:
            return {r[0] for r in conn.execute("SELECT slug FROM webapp.repos").fetchall()}
    except Exception:
        return None


def _warn_unloaded(slugs: list[str], loaded: Optional[set[str]]) -> None:
    if loaded is None:
        return
    for slug in slugs:
        if slug not in loaded:
            print(f"   ⚠️  {slug} não está carregado na biblioteca deste servidor")


_LOWER_PARTICLES = {"da", "de", "do", "das", "dos", "e"}


def _person_name(raw: str) -> str:
    """'CAUA MARTINS DA SILVA' -> 'Caua Martins da Silva'."""
    words = raw.strip().lower().split()
    return " ".join(w if (i and w in _LOWER_PARTICLES) else w.capitalize() for i, w in enumerate(words))


def _cmd_import(args) -> None:
    """New students get their matrícula as password and must change it on first login.
    Existing ones only get name/repos/etc. updated, unless --reset-passwords."""
    loaded = _loaded_slugs()
    created, reset, updated, skipped = [], [], 0, []
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = _person_name(row["Nome"])
            login = row["Usuário"].strip().lower()
            matricula = row["Matrícula"].strip()
            repos = [slug_for(r.strip()) for r in row["Repositório(s)"].split(",") if r.strip()]
            if not repos:
                skipped.append(f"{name} ({login})")
                continue
            if not matricula:
                skipped.append(f"{name} ({login}, sem matrícula)")
                continue
            existed = get_user(login) is not None
            set_password = not existed or args.reset_passwords
            upsert_user(
                login, name=name, repos=repos, matricula=matricula, email=row["E-mail"].strip(),
                github=row["Username(s) no GitHub"].strip(),
                password=matricula if set_password else None, must_change=True if set_password else None,
            )
            if not existed:
                created.append(f"{login} ({name})")
            elif set_password:
                reset.append(f"{login} ({name})")
            else:
                updated += 1
            _warn_unloaded(repos, loaded)

    if created:
        print(f"Criados ({len(created)}):", "; ".join(created))
    if reset:
        print(f"Senha redefinida para a matrícula ({len(reset)}):", "; ".join(reset))
    print(f"{updated} já existentes atualizados sem mudar a senha.")
    if created or reset:
        print("Login: usuário do SIGAA ou matrícula; senha inicial: a matrícula (troca obrigatória no 1º acesso).")
    if skipped:
        print("Não criados (use `add` depois):", "; ".join(skipped))


def _cmd_add(args) -> None:
    repos = [slug_for(r) for r in args.repo] if args.repo else None
    is_new = get_user(args.login.lower()) is None
    initial = args.password or (args.matricula if is_new else None)
    password = upsert_user(args.login, name=args.name or "", repos=repos, is_admin=args.admin or None,
                           github=args.github, matricula=args.matricula, password=initial,
                           must_change=(not args.password) if initial or is_new else None)
    _warn_unloaded(repos or [], _loaded_slugs())
    if not password:
        print(f"{args.login.lower()}: atualizado (senha mantida)")
    elif args.password:
        print(f"{args.login.lower()}: ok — senha definida")
    elif args.matricula:
        print(f"{args.login.lower()}: ok — senha inicial: a matrícula (troca obrigatória no 1º acesso)")
    else:
        print(f"{args.login.lower()}: ok — senha provisória: {password} (troca obrigatória no 1º acesso)")


def _cmd_repos(args) -> None:
    if get_user(args.login.lower()) is None:
        sys.exit(f"Usuário {args.login} não existe.")
    repos = [slug_for(r) for r in args.repo]
    upsert_user(args.login, repos=repos)
    _warn_unloaded(repos, _loaded_slugs())
    print(f"{args.login.lower()}: repositórios = {', '.join(repos) or '(nenhum)'}")


def _cmd_password(args) -> None:
    login = args.login.lower()
    with _db() as conn:
        row = conn.execute("SELECT matricula FROM webapp.users WHERE username = %s", (login,)).fetchone()
    if row is None:
        sys.exit(f"Usuário {args.login} não existe.")
    if args.password:
        upsert_user(login, password=args.password, must_change=False)
        print(f"{login}: senha definida")
    elif row[0]:
        upsert_user(login, password=row[0], must_change=True)
        print(f"{login}: senha redefinida para a matrícula (troca obrigatória no próximo acesso)")
    else:
        password = upsert_user(login, password=new_password(), must_change=True)
        print(f"{login}: senha provisória: {password} (troca obrigatória no próximo acesso)")


def _cmd_delete(args) -> None:
    print("removido" if delete_user(args.login) else "não encontrado")


def _cmd_list(_args) -> None:
    # participant_id deliberately not printed: it is what keeps votes anonymous.
    for username, name, matricula, repos, is_admin, _participant_id in list_users():
        print(f"{'[admin] ' if is_admin else ''}{username:20} {matricula or '':12} {name:42} {', '.join(repos)}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.users", description="Contas de acesso do app web.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("import", help="cria/atualiza alunos a partir do CSV do SIGAA")
    p.add_argument("csv")
    p.add_argument("--reset-passwords", action="store_true",
                   help="volta a senha de quem já existe para a matrícula (com troca obrigatória)")
    p.set_defaults(func=_cmd_import)

    p = sub.add_parser("add", help="cria um usuário (ou atualiza nome/repos/admin de um existente)")
    p.add_argument("login")
    p.add_argument("--name")
    p.add_argument("--repo", action="append", default=[], help="owner/repo ou URL; repita para vários")
    p.add_argument("--github")
    p.add_argument("--matricula", help="usuário novo: vira a senha inicial (troca obrigatória no 1º acesso)")
    p.add_argument("--admin", action="store_true")
    p.add_argument("--password", help="senha definitiva; sem ela, o usuário novo recebe a matrícula ou uma "
                                      "senha provisória e troca no 1º acesso")
    p.set_defaults(func=_cmd_add)

    p = sub.add_parser("repos", help="substitui a lista de repositórios de um usuário")
    p.add_argument("login")
    p.add_argument("repo", nargs="*")
    p.set_defaults(func=_cmd_repos)

    p = sub.add_parser("password", help="redefine a senha para a matrícula (ou provisória), com troca obrigatória")
    p.add_argument("login")
    p.add_argument("--password", help="define esta senha, sem exigir troca")
    p.set_defaults(func=_cmd_password)

    p = sub.add_parser("delete", help="remove um usuário")
    p.add_argument("login")
    p.set_defaults(func=_cmd_delete)

    sub.add_parser("list", help="lista os usuários").set_defaults(func=_cmd_list)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
