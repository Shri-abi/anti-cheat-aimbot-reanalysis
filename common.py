"""Shared loaders for the GAN-Aimbots offline reanalysis (data analysis only).

No aimbot code is imported or executed anywhere in this directory.
Run scripts with:  .venv/bin/python -E -s <script>.py  (scripts live apart from the untrusted data in extracted/).

Identifier handling
-------------------
`hwid` in the released JSON is a machine (MAC-address) identifier. It is a persistent
device identifier, NOT a verified participant. This module:
  * reads it only to compute a keyed pseudonym  HMAC-SHA256(secret salt, hwid)[:12]
  * never returns, prints or writes the raw value or the raw file names
    (file names also embed the hwid).
The secret salt lives in private/salt.key (created on first use, mode 600) and must not be
published or copied into outputs. Pseudonyms are called "device groups" (dg_...).
"""
import glob
import hashlib
import hmac
import json
import os
import secrets

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "extracted", "data")
PRIVATE = os.path.join(HERE, "private")
COLLECTIONS = {1: "data_collection_1", 2: "data_collection_2", 3: "data_collection_3"}

# Expected structure, from the authors' collection scripts (code/data_collection_*.py)
EXPECTED = {
    1: dict(n_files=4, order=["none", "none", "ease_light", "ease_strong"], frames=[10500] * 4),
    2: dict(n_files=4, order=["none", "none", "gan_group0", "gan_group1"], frames=[10500] * 4),
    # collection 3: two practice games (none, light; 10 min), then 4 test games (2.5 min)
    # in RANDOM order of {none, light, strong, gan_group0}
    3: dict(n_files=6, order=["none", "ease_light", "*", "*", "*", "*"], frames=[21000, 21000] + [5250] * 4),
}
FEATURE_KEYS = ("actions", "damages", "ammos", "weapons", "frags", "deaths", "velocities",
                "enemy_bbs", "enemy_vels")


def _salt():
    os.makedirs(PRIVATE, exist_ok=True)
    p = os.path.join(PRIVATE, "salt.key")
    if not os.path.exists(p):
        with open(p, "w") as f:
            f.write(secrets.token_hex(32))
        os.chmod(p, 0o600)
    with open(p) as f:
        return bytes.fromhex(f.read().strip())


_SALT = None


def pseudonym(value, prefix="dg"):
    global _SALT
    if _SALT is None:
        _SALT = _salt()
    h = hmac.new(_SALT, str(value).encode(), hashlib.sha256).hexdigest()[:12]
    return f"{prefix}_{h}"


def cond(a):
    """Normalise the aimbot field: None / 'none' -> 'none'."""
    return "none" if a is None or a == "none" else str(a)


def episode_paths(coll):
    """Sorted list of episode JSON paths for a collection (paths contain raw hwid: keep private)."""
    return sorted(glob.glob(os.path.join(DATA, COLLECTIONS[coll], "*.json")))


def parse_name(path):
    """Return (session_key_raw, episode_index) from '{x}_{hwid}_{name}_episode{k}.json'."""
    b = os.path.basename(path)[:-5]
    parts = b.split("_")
    ep = int(parts[-1].replace("episode", ""))
    return parts[0] + "_" + parts[1], ep


def load_episode(path):
    with open(path) as f:
        return json.load(f)


def episode_meta(coll, path, d):
    """Pseudonymised metadata record; contains no raw identifiers."""
    sess_raw, ep = parse_name(path)
    return dict(
        coll=coll,
        dg=pseudonym(d["hwid"]),
        sess=pseudonym(f"{coll}:{sess_raw}", "ss"),
        ep=ep,
        cond=cond(d["aimbot"]),
    )
