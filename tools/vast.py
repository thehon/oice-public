#!/usr/bin/env python3
"""F7 Task 17c. One Vast.ai instance per sweep, then destroy it.

The sweep driver does not import this module. This module builds a Host
and hands it to sweep.run_sweep. The Vast API key is read here and sent
only as an Authorization header to console.vast.ai. It is never placed
in an SSH command, a remote file, or the instance environment.

The GitHub credential is a contents token from a file, not the ambient
`gh` token. It is copied to the box as a file that `GIT_ASKPASS` reads.
A classic token that advertises scopes is refused. An empty scope header
only proves the token is not that kind of classic token.

`.env` is read here, and only `VAST_API_KEY` and `GITHUB_PAT` are taken
from it. Both names are removed from this process's environment before
any child starts, so `ssh`, `git`, and `make` do not inherit them. A
group- or world-readable file is refused before it is read, and a value
is never printed. The sweep key is `~/.config/oice/vast_ed25519`. Its
public half is registered with Vast before create. The `finally` that
destroys the instance removes a key this invocation created. A key already
on the account is left there, so a dry-run cannot drop a sweep that is
using it.

Checksums are verified on this machine before destroy. Destroy also runs
from `finally`, and `--reap` destroys any instance whose label deadline
has passed, which is the path that still runs when this process is killed.
`--reap` does not know whether that instance is abandoned or still in the
checksum step: a deadline is a deadline, and a second terminal can destroy
a sweep that has gone past it.

Vast does not take a renter-chosen end time. `end_date` on an instance is
the host's offer lifetime, locked at rental, not a field of create. The
hour cap is therefore the label plus `--reap`, not a marketplace timer.

The box credential is `GIT_ASKPASS` reading a file. `origin` never contains
the token. `core.askPass` is a path. Both files are removed when the sweep
ends, not copied into `.git/config`.
"""
from __future__ import annotations

import argparse
import email.message
import io
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import agree  # noqa: E402
import panel as panel_tool  # noqa: E402
import sweep  # noqa: E402  (tools/ is this file's directory when run as a script)

ROOT = Path(__file__).resolve().parent.parent
KEY_PATH = Path.home() / ".config" / "oice" / "vast_ed25519"
# The sweeps currently on boxes. s30, s32, s33 and s33c are finished and
# collected (FINDINGS s30, R7b, R7c). 12.2's s34 is two boxes, one per
# exploiter arm: s34a (from the ship) and s34b (from s32) (2026-10-29).
# s34a2 and s34b2 are collected (FINDINGS 12.3). 12.4 is two boxes: s35, the
# defender with EXP1 in one pool slot, and s35c, its fresh matched control (2026-10-30).
# Both are collected (FINDINGS 12.4). 12.4c is one box: s37, s34a2's recipe
# against the plain ship (the delay-14 control, 2026-10-30). s37 is collected
# (FINDINGS 12.4c). 12.4d is three boxes, one per seed, each with a delay-14
# and a delay-8 arm (2026-10-30). s38a-c are collected (FINDINGS 12.4d). 12.7
# is five boxes, the ship recipe at delay 14 and 8, one seed each (2026-10-30).
# s39a-e are collected (s39b's delay-14 arm failed to collect); s39b2 reruns that
# arm (2026-10-31).
# s39b2 is collected (FINDINGS 12.7). 12.9 is two boxes, exploiters of the 12.7
# pick + search: s40a (from the pick) and s40b (from EXP1) (2026-10-31). Both
# failed to collect; s40a2 and s40b2 rerun them (2026-11-01).
BOX_SWEEPS = tuple(ROOT / "sweeps" / f"{name}.json" for name in (
    "s40a2", "s40b2"))
DOTENV_KEYS = ("VAST_API_KEY", "GITHUB_PAT")
API = "https://console.vast.ai"
# vastai/base-image README, tag format, CUDA 12.8.1 devel on Ubuntu 24.04.
# That image starts sshd and writes the account key. A bare nvidia/cuda tag
# does neither, and ssh_direct has nothing to connect to. A later tag is an
# edit of this line.
IMAGE = "vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu24.04"
REPO = "https://github.com/thehon/oice.git"
MAX_INSTANCES = 6
MAX_HOURS = 8
# The ladder is the arm's wall clock now: 100M steps train in ninety
# seconds and the twenty CPU cells took 2.5 h on 12 cores (2026-09-30).
# A sweep or ladder job rents cores; a smoke rents the cheapest box.
MIN_CORES_SMOKE = 8
MIN_CORES_LADDER = 32
LABEL = re.compile(r"^oice:([a-z0-9][a-z0-9-]*):(\d+)$")
APT = (
    "apt-get update && apt-get install -y "
    "build-essential clang git curl unzip ca-certificates tmux "
    "python3-venv python3-dev openjdk-21-jdk-headless "
    "libgl1-mesa-dev libx11-dev libomp-dev libomp-18-dev ccache"
)


def label_for(sweep_id: str, deadline: int) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", sweep_id):
        raise SystemExit(f"vast: sweep id {sweep_id!r} is not a label token")
    return f"oice:{sweep_id}:{int(deadline)}"


def parse_label(label: str) -> tuple[str, int] | None:
    match = LABEL.fullmatch(label or "")
    if not match:
        return None
    return match.group(1), int(match.group(2))


def assert_contents_only(scopes: str) -> None:
    """Refuse a token that advertises classic scopes.

    An empty X-OAuth-Scopes header proves the token is not a classic token
    with scopes. It does not prove the token is fine-grained: a classic
    token with zero scopes presents the same empty header, is accepted here,
    and fails later at push.
    """
    if scopes.strip():
        raise SystemExit(
            f"vast: refused a token that advertises scopes {scopes.strip()!r}; "
            "the box credential is Contents read and write and nothing else")


def load_contents_token(path: Path, ambient: str | None) -> str:
    token = path.read_text(encoding="utf-8").strip()
    if not token or any(ch.isspace() for ch in token):
        raise SystemExit("vast: the contents-token file is empty or not a single token")
    if ambient and token == ambient.strip():
        raise SystemExit(
            "vast: refused the ambient gh token; it carries repo, workflow, gist and read:org")
    return token


def compute_cap(offer: dict) -> float:
    """Search reports 860 for a capability of 8.6. A value already below 20
    is the major.minor form the self-test uses."""
    raw = float(offer.get("compute_cap") or 0)
    if raw >= 20:
        raw /= 100.0
    return raw


# Xeons of the E5/E7 v2-v4 generations and the Silver/Bronze lines run the
# ladder at a third of a modern core's pace: the 2026-09-30 box, 36
# threads of an E5-2686 v4, had no cell after 75 minutes where a 12-thread
# i5 had six. A job that rents cores skips them; a smoke does not care.
SLOW_CPU = re.compile(r"E5-|E7-|\bv[234]\b|Silver|Bronze", re.IGNORECASE)


# tools/eval.py runs one job per (cell, seed): 20 cells times 3 seeds.
# Threads past that sit idle, so the ladder's speed stops at 60.
LADDER_JOBS = 60
# A ladder rent takes the fastest box at or under this price. The ladder
# is the wall clock, and on 2026-10-06 a 32-thread Ryzen 3950X took 100
# min an arm where 64 fast threads take one wave.
LADDER_DPH_CAP = 0.75
# Mining cards: compute capability 8 on paper, a fraction of the FP32.
SLOW_GPU = re.compile(r"\bCMP\b", re.IGNORECASE)


# cpu_ghz is the host's own report. Some say 6 or 7 GHz for a 32-thread
# share, which would outrank 64 real threads; a modern core's boost is
# about this, so a higher figure counts as this.
LADDER_MAX_GHZ = 4.5


def ladder_speed(offer: dict) -> float:
    """Threads the ladder can use, times clock (capped)."""
    cores = min(float(offer.get("cpu_cores_effective") or 0), LADDER_JOBS)
    ghz = min(float(offer.get("cpu_ghz") or 0), LADDER_MAX_GHZ)
    return cores * (ghz if ghz > 0 else 1.0)


def cpu_score(offer: dict) -> float:
    """Effective threads times clock: the ladder's throughput, roughly."""
    cores = float(offer.get("cpu_cores_effective") or 0)
    ghz = float(offer.get("cpu_ghz") or 0)
    return cores * (ghz if ghz > 0 else 1.0)


# Machines whose boxes never accepted our key. 149416 (RTX 4500Ada, FR):
# four rentals on 2026-10-08, sshd up, key offered and rejected even with
# onstart writing authorized_keys. choose_offer ranked it first every time.
# 152677 (host 51010, Taiwan): two instances in a row never accepted the account key (2026-10-12).
# 59090 (host 453772, New York): three s30 instances on 2026-10-22, ssh port refused, then offline.
BAD_MACHINES = frozenset({149416, 152677, 38448, 120760, 149964, 59090})
# 2026-10-12: three instances on two machines behind <host> (Taiwan)
# never accepted the account key. The provider, not one machine.
# 120760 (Threadripper 3990X, A100 PCIe, <host>): ranked first, then two
# panel rentals sat at 0 cells for 2.5 h and the s22 512 arms crawled there (2026-10-12).
# 2026-10-15: machines 149964 and 153699 (host 570868, <host>, NL)
# never accepted the account key, two s25 rentals in a row.
# 2026-10-30: <host> (384 threads) ranked first for s34b three times:
# launch 1 trained, then launch 2 closed ssh at the CUDA check and the
# relaunch failed its git clone (receive failure).
BAD_IPS = frozenset({"211.21.106.81", "178.226.163.63", "70.78.140.110"})


def choose_offer(offers: list[dict], min_cores: int = MIN_CORES_SMOKE) -> dict:
    """The on-demand Ampere-or-later offer with at least `min_cores`
    effective vCPU and CUDA 12. A smoke (min_cores 8) takes the cheapest.
    A job that rents cores for the ladder (MIN_CORES_LADDER) skips the
    slow Xeon generations and mining cards, and takes the fastest offer
    (ladder_speed) at or under LADDER_DPH_CAP, the cheaper on a tie. With
    nothing under the cap it takes the cheapest per unit of speed."""
    renting_cores = min_cores >= MIN_CORES_LADDER
    ok = []
    for offer in offers:
        kind = str(offer.get("type") or "ondemand")
        if kind not in ("ondemand", "on-demand"):
            continue
        if offer.get("machine_id") in BAD_MACHINES:
            continue
        if str(offer.get("public_ipaddr") or "").strip() in BAD_IPS:
            continue
        if float(offer.get("cpu_cores_effective") or 0) < min_cores:
            continue
        if float(offer.get("cuda_max_good") or 0) < 12:
            continue
        if compute_cap(offer) < 8:
            continue
        if renting_cores and SLOW_CPU.search(str(offer.get("cpu_name") or "")):
            continue
        if renting_cores and SLOW_GPU.search(str(offer.get("gpu_name") or "")):
            continue
        ok.append(offer)
    if not ok:
        raise SystemExit(f"vast: no on-demand Ampere offer with {int(min_cores)} vCPU and CUDA 12")
    if renting_cores:
        price = lambda offer: float(offer.get("dph_total") or 1e9)
        capped = [offer for offer in ok if price(offer) <= LADDER_DPH_CAP]
        if capped:
            return max(capped, key=lambda offer: (ladder_speed(offer), -price(offer)))
        return min(ok, key=lambda offer: price(offer) / max(ladder_speed(offer), 1e-9))
    return min(ok, key=lambda offer: float(offer.get("dph_total") or 1e9))


def _instance_ids(api) -> set[int]:
    fn = getattr(api, "instances", None)
    if fn is None:
        return set()
    try:
        rows = fn()
    except Exception:
        return set()
    found = set()
    for row in rows or []:
        if isinstance(row, dict) and row.get("id") is not None:
            try:
                found.add(int(row["id"]))
            except (TypeError, ValueError):
                continue
    return found


def _remember_instance(created: list[int], instance_id: int) -> None:
    if instance_id not in created:
        created.append(instance_id)


def create_first(api, offers: list[dict], min_cores: int, sweep_id: str,
                 deadline: int, public: str | None, tries: int = 5,
                 created: list[int] | None = None) -> int:
    """Create on the best offer. The bundles search can keep listing an
    offer that is already gone (no_such_ask, 2026-10-09, twice on one id);
    that offer is dropped and the next best is tried, up to `tries`.

    Every id this call obtains is appended to `created`, including one the
    server created and the client then failed to parse. A retry must not
    leave that first instance untracked."""
    owned = created if created is not None else []
    remaining = list(offers)
    for _ in range(tries):
        offer = choose_offer(remaining, min_cores)
        before = _instance_ids(api)
        instance_id = None
        failed: SystemExit | None = None
        try:
            instance_id = api.create(int(offer["id"]), sweep_id, deadline, public=public)
        except SystemExit as exc:
            failed = exc
        if instance_id is not None:
            _remember_instance(owned, int(instance_id))
        for extra in sorted(_instance_ids(api) - before):
            _remember_instance(owned, extra)
        if failed is None:
            return int(instance_id)
        if "no_such_ask" not in str(failed):
            raise failed
        print(f"vast: offer {offer['id']} is gone (no_such_ask); trying the next", flush=True)
        remaining = [o for o in remaining if o.get("id") != offer.get("id")]
    raise SystemExit(f"vast: {tries} offers in a row were gone (no_such_ask)")


def offers_with(api, min_cores: int) -> list[dict]:
    """api.search with the core floor. A fake API in a self-test may take
    no argument; it then returns what it returns."""
    try:
        return api.search(min_cores)
    except TypeError:
        return api.search()


def reap(instances: list[dict], now: float, destroy) -> list[int]:
    """Destroy our instances whose label deadline has passed.

    A sweep still verifying past its deadline is destroyed too. The deadline
    is the cap; `--reap` does not try to tell an abandoned instance from one
    this process is still using.
    """
    killed = []
    for inst in instances:
        parsed = parse_label(str(inst.get("label") or ""))
        if parsed and parsed[1] < now:
            destroy(int(inst["id"]))
            killed.append(int(inst["id"]))
    return killed


# An OpenSSH public line: type, base64 body, optional comment of plain words.
_PUBLIC_LINE = re.compile(r"(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp256) [A-Za-z0-9+/=]+( [A-Za-z0-9@._-]+)?")


def onstart_for(public: str) -> str:
    """The container writes our key itself. On 2026-10-07/08 four hosts ran
    the pinned image with sshd up and the account key registered, and every
    one rejected it: the key never reached authorized_keys. A public key is
    not a secret; the line is checked so it cannot carry shell."""
    line = public.strip()
    if not _PUBLIC_LINE.fullmatch(line):
        raise SystemExit("vast: the public key is not a plain OpenSSH line")
    q = shlex.quote(line)
    return ("mkdir -p /root/.ssh && chmod 700 /root/.ssh && "
            f"(grep -qxF {q} /root/.ssh/authorized_keys 2>/dev/null || "
            f"echo {q} >> /root/.ssh/authorized_keys) && "
            "chmod 600 /root/.ssh/authorized_keys")


def create_body(sweep_id: str, deadline: int, public: str | None = None) -> dict:
    # No end_date. Vast treats that as the host's offer lifetime, not a
    # renter deadline, and create does not accept one. The cap is the label.
    body = {
        "image": IMAGE,
        "disk": 40,
        "runtype": "ssh_direct",
        "label": label_for(sweep_id, deadline),
    }
    if public:
        body["onstart"] = onstart_for(public)
    return body


def retry_after_seconds(detail: str) -> float:
    """Seconds to wait after a 429. Missing or unusable values sleep 1.
    The cap is 10 so a large retry_after cannot stall a sweep."""
    seconds = 1.0
    try:
        parsed = json.loads(detail)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and "retry_after" in parsed:
        try:
            seconds = float(parsed["retry_after"])
        except (TypeError, ValueError):
            seconds = 1.0
    if not math.isfinite(seconds) or seconds < 0:
        seconds = 1.0
    return min(seconds, 10.0)


class VastAPI:
    """HTTP to console.vast.ai. `key` is used only as a header."""

    def __init__(self, key: str, opener=None, sleep=None):
        if not key or any(ch.isspace() for ch in key):
            raise SystemExit("vast: VAST_API_KEY is missing")
        self.key = key
        self.opener = opener or urllib.request.urlopen
        self.sleep = sleep or time.sleep

    def request(self, method: str, path: str, payload: dict | None = None,
                missing_ok: bool = False):
        url = API + path
        if self.key in url:
            raise SystemExit("vast: the API key was about to be placed in a URL")
        data = None if payload is None else json.dumps(payload).encode()
        # One try plus three retries. A 429 on the fourth answer is the failure.
        retries = 0
        while True:
            req = urllib.request.Request(url, data=data, method=method)
            req.add_header("Authorization", f"Bearer {self.key}")
            if data is not None:
                req.add_header("Content-Type", "application/json")
            try:
                with self.opener(req, timeout=60) as resp:
                    body = resp.read().decode()
                break
            except urllib.error.HTTPError as exc:
                if missing_ok and exc.code == 404:
                    return []
                detail = exc.read().decode(errors="replace")
                if exc.code == 429 and retries < 3:
                    self.sleep(retry_after_seconds(detail))
                    retries += 1
                    continue
                moved = exc.headers.get("Location") if exc.headers else None
                if moved and 300 <= exc.code < 400:
                    detail = f"{detail.strip()} (moved to {moved})"
                if self.key in detail:
                    detail = detail.replace(self.key, "[redacted]")
                raise SystemExit(f"vast: {method} {path} failed: {exc.code} {detail}") from None
        parsed = json.loads(body or "{}")
        if isinstance(parsed, (dict, list)):
            return parsed
        raise SystemExit(f"vast: {method} {path} returned {type(parsed).__name__}")

    def instances(self) -> list[dict]:
        # GET /api/v0/instances/ returns 410 and names this path.
        payload = self.request("GET", "/api/v1/instances/")
        if isinstance(payload, list):
            return list(payload)
        return list(payload.get("instances") or [])

    def search(self, min_cores: int = MIN_CORES_SMOKE) -> list[dict]:
        query = {
            "verified": {"eq": True},
            "rentable": {"eq": True},
            "num_gpus": {"eq": 1},
            "cpu_cores_effective": {"gte": int(min_cores)},
            "cuda_max_good": {"gte": 12.0},
            "type": "ondemand",
            "order": [["dph_total", "asc"]],
            # The cheapest 20 are all 32-thread boxes; a ladder rent
            # needs to see the 64-thread ones above them.
            "limit": 20 if min_cores < MIN_CORES_LADDER else 200,
        }
        encoded = urllib.parse.urlencode({"q": json.dumps(query)})
        payload = self.request("GET", f"/api/v0/bundles/?{encoded}")
        if isinstance(payload, list):
            return list(payload)
        return list(payload.get("offers") or [])

    def create(self, offer_id: int, sweep_id: str, deadline: int,
               public: str | None = None) -> int:
        if len(self.instances()) >= MAX_INSTANCES:
            raise SystemExit(f"vast: instance cap is {MAX_INSTANCES}; refusing to create another")
        body = create_body(sweep_id, deadline, public)
        payload = self.request("PUT", f"/api/v0/asks/{int(offer_id)}/", body)
        if not isinstance(payload, dict):
            raise SystemExit(f"vast: create returned no object: {type(payload).__name__}")
        new_id = payload.get("new_contract")
        if not new_id:
            raise SystemExit(f"vast: create returned no new_contract: {payload}")
        return int(new_id)

    def show(self, instance_id: int) -> dict:
        payload = self.request("GET", f"/api/v0/instances/{int(instance_id)}/")
        if isinstance(payload, dict) and isinstance(payload.get("instances"), dict):
            return payload["instances"]
        if isinstance(payload, dict):
            return payload
        raise SystemExit(f"vast: instance {instance_id} returned no object")

    def destroy(self, instance_id: int) -> None:
        self.request("DELETE", f"/api/v0/instances/{int(instance_id)}/")

    def ssh_keys(self) -> list[dict]:
        # https://docs.vast.ai — GET /api/v0/ssh/ returns an array. A wrapper
        # object with ssh_keys or keys is accepted too. 404 is an empty account.
        payload = self.request("GET", "/api/v0/ssh/", missing_ok=True)
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        if isinstance(payload, dict):
            for name in ("ssh_keys", "keys"):
                rows = payload.get(name)
                if isinstance(rows, list):
                    return [row for row in rows if isinstance(row, dict)]
        return []

    def create_ssh_key(self, public: str) -> int | None:
        # POST /api/v0/ssh/ {"ssh_key": "<openssh line>"}. Response key.id.
        # Without the slash the API answers 308, which urllib follows for a
        # GET but not for a POST (2026-10-05).
        # Docs: the key must be registered before an instance is created.
        payload = self.request("POST", "/api/v0/ssh/", {"ssh_key": public})
        if not isinstance(payload, dict):
            return None
        key = payload.get("key")
        if isinstance(key, dict) and key.get("id"):
            return int(key["id"])
        if payload.get("id"):
            return int(payload["id"])
        return None

    def delete_ssh_key(self, key_id: int) -> None:
        self.request("DELETE", f"/api/v0/ssh/{int(key_id)}/")

    def attach_instance_ssh(self, instance_id: int, public: str) -> None:
        # POST /api/v0/instances/{id}/ssh/ {"ssh_key": ...}. Docs: a Docker
        # instance takes a key after create. Two hosts in a row (2026-10-07/08)
        # never wrote the account key and refused publickey for 15+ minutes.
        self.request("POST", f"/api/v0/instances/{int(instance_id)}/ssh/", {"ssh_key": public})

    def request_logs(self, instance_id: int, tail: int = 200) -> str:
        # PUT /api/v0/instances/request_logs/{id}/ answers result_url, a
        # presigned download that fills a few seconds later. The download
        # carries no Authorization header: the URL is the credential.
        payload = self.request(
            "PUT", f"/api/v0/instances/request_logs/{int(instance_id)}/",
            {"tail": str(int(tail)), "daemon_logs": "true"})
        url = payload.get("result_url") if isinstance(payload, dict) else None
        if not url:
            return f"(no result_url: {payload.get('msg') if isinstance(payload, dict) else payload})"
        for _ in range(10):
            try:
                with urllib.request.urlopen(url, timeout=20) as resp:
                    return resp.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as exc:
                if exc.code not in (403, 404):
                    return f"(log download failed: {exc.code})"
            except (urllib.error.URLError, TimeoutError) as exc:
                return f"(log download failed: {exc})"
            time.sleep(3)
        return "(log not ready after 30 s)"


# start_trainer sends this text. bash must not inherit the SSH channel:
# sshd holds the channel until every stdout holder closes it, so a child
# that keeps the fds makes start_trainer return only when training ends.
TRAINER_LAUNCH = (
    "import subprocess,sys\n"
    "command,console,sentinel,cwd=sys.argv[1:5]\n"
    "wrapper=command+' > '+console+' 2>&1; echo $? > '+sentinel\n"
    "proc=subprocess.Popen(['bash','-c',wrapper],cwd=cwd,start_new_session=True,"
    "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
    "print(proc.pid)\n"
)


class SshHost:
    """A Host the sweep driver can run. No Vast types in here."""

    def __init__(self, user: str, hostname: str, port: int, remote_root: str,
                 identity: str | None = None):
        self.user = user
        self.hostname = hostname
        self.port = int(port)
        self.remote_root = remote_root
        self.identity = identity or str(KEY_PATH)
        self._ssh = ssh_argv(self.user, self.hostname, self.port, self.identity)

    def _scp(self) -> list[str]:
        return [
            "scp", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "IdentitiesOnly=yes", "-i", self.identity,
            "-P", str(self.port),
        ]

    # errors="replace": the trainer's console is box-drawing UTF-8, and
    # `tail -c` can start inside a character. A strict decode raised
    # UnicodeDecodeError out of poll and took the first step-4 sweep down
    # twelve minutes in (2026-09-30). The bytes that matter are ASCII rows.
    def run(self, cmd: str):
        remote = f"cd {shlex.quote(self.remote_root)} && {cmd}" if self.remote_root else cmd
        proc = subprocess.run(
            self._ssh + [remote], capture_output=True, text=True, errors="replace")
        return proc.returncode, proc.stdout, proc.stderr

    def run_raw(self, cmd: str):
        proc = subprocess.run(
            self._ssh + [cmd], capture_output=True, text=True, errors="replace")
        return proc.returncode, proc.stdout, proc.stderr

    def put(self, local: str, remote: str) -> None:
        subprocess.run(
            self._scp() + [local, f"{self.user}@{self.hostname}:{remote}"],
            check=True)

    def get(self, remote: str, local: str) -> None:
        subprocess.run(
            self._scp() + [f"{self.user}@{self.hostname}:{remote}", local],
            check=True)

    def path_exists(self, path: str) -> bool:
        rc, out, _ = self.run_raw(f"test -e {shlex.quote(path)} && echo yes")
        return rc == 0 and out.strip() == "yes"

    def read_text(self, path: str) -> str:
        rc, out, err = self.run_raw(f"cat {shlex.quote(path)}")
        if rc != 0:
            raise SystemExit(f"vast: reading {path} failed: {err}")
        return out

    def leader_alive(self, pid: int) -> bool:
        script = (
            "import os,sys\nfrom pathlib import Path\n"
            "pid=int(sys.argv[1])\n"
            "stat=Path('/proc/%d/stat'%pid)\n"
            "if not stat.exists():\n sys.exit(1)\n"
            "state=stat.read_text().rsplit(')',1)[-1].split()[0]\n"
            "if state=='Z':\n sys.exit(1)\n"
            "sys.exit(0 if os.getsid(pid)==pid else 1)\n"
        )
        rc, _, _ = self.run_raw(f"python3 -c {shlex.quote(script)} {int(pid)}")
        return rc == 0

    def signal_group(self, pid: int, sig: int) -> None:
        self.run_raw(f"kill -{int(sig)} -- -{int(pid)}")

    def start_trainer(self, command: str, console: str, sentinel: str) -> int:
        cwd = f"{self.remote_root}/third_party/PufferLib"
        rc, out, err = self.run_raw(
            "python3 -c " + shlex.quote(TRAINER_LAUNCH) + " "
            + shlex.quote(command) + " " + shlex.quote(console) + " "
            + shlex.quote(sentinel) + " " + shlex.quote(cwd))
        if rc != 0 or not out.strip().isdigit():
            raise SystemExit(f"vast: the trainer did not start: {err or out}")
        return int(out.strip())

    @property
    def gpu(self) -> str:
        rc, out, _ = self.run("nvidia-smi --query-gpu=name --format=csv,noheader")
        return out.strip().splitlines()[0] if rc == 0 and out.strip() else "none"

    @property
    def cpu(self) -> str:
        _, out, _ = self.run("lscpu")
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
        return "unknown"

    @property
    def vcpu(self) -> int:
        """The CPUs this container may use. nproc counts the host's, and a
        Vast box with 64 effective cores can sit on a 256-thread host, so
        the cgroup quota caps it."""
        _, out, _ = self.run("python3 -c " + shlex.quote(CPU_COUNT))
        return int(out.strip() or "0")


# Affinity, then the cgroup v2 or v1 CPU quota, whichever is smaller.
CPU_COUNT = (
    "import os\n"
    "n = len(os.sched_getaffinity(0))\n"
    "def cap(quota, period):\n"
    "    q, p = int(quota), int(period)\n"
    "    return n if q <= 0 or p <= 0 else min(n, max(1, q // p))\n"
    "try:\n"
    "    quota, period = open('/sys/fs/cgroup/cpu.max').read().split()\n"
    "    if quota != 'max':\n"
    "        n = cap(quota, period)\n"
    "except (OSError, ValueError):\n"
    "    try:\n"
    "        n = cap(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read(),\n"
    "                open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())\n"
    "    except (OSError, ValueError):\n"
    "        pass\n"
    "print(n)\n"
)


def stage_and_put(host, remote: str, text: str, mode: int) -> None:
    """Stage on this machine with mkstemp, then copy. The remote path is not
    a local path: prefixing it with /tmp produced /tmp/tmp, which does not
    exist, and a fixed name would leave the token world-guessable here."""
    fd, name = tempfile.mkstemp(prefix="oice-")
    try:
        os.fchmod(fd, mode)
        os.write(fd, text.encode())
        os.close(fd)
        fd = -1
        host.put(name, remote)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(name)
        except OSError:
            pass


def install_push_credential(host: SshHost, token: str) -> None:
    """Point git at an askpass script. origin is not given the token.

    The token file has to still be there when box_collect pushes, so this
    does not delete it. clear_push_credential does, at the end.
    """
    stage_and_put(host, "/tmp/oice-token", token + "\n", 0o600)
    stage_and_put(host, "/tmp/oice-askpass", "#!/bin/sh\ncat /tmp/oice-token\n", 0o700)
    script = (
        "set -euo pipefail\n"
        "cd \"$1\"\n"
        "git config user.email oice-sweep@local\n"
        "git config user.name oice-sweep\n"
        "git config core.askPass /tmp/oice-askpass\n"
        "url=$(git remote get-url origin)\n"
        "case \"$url\" in *://*:*@*) echo 'origin url contains a credential' >&2; exit 1 ;; esac\n"
    )
    stage_and_put(host, "/tmp/oice-git-ident.sh", script, 0o700)
    rc, _, err = host.run_raw("bash /tmp/oice-git-ident.sh " + shlex.quote(host.remote_root))
    host.run_raw("rm -f /tmp/oice-git-ident.sh")
    if rc != 0:
        raise SystemExit(f"vast: git identity was not set: {err}")


def clear_push_credential(host: SshHost) -> None:
    host.run_raw("rm -f /tmp/oice-token /tmp/oice-askpass")


def still_up(run_id: str, instance_id: int, deadline: int, reason: str) -> str:
    """Name the failure. A checksum miss and a low agreement rate are not
    the same sentence."""
    when = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(deadline))
    return (
        f"vast: verify failed on {run_id} ({reason}); instance {instance_id} is still up "
        f"until {when}. python3 tools/vast.py --reap"
    )


def ssh_argv(user: str, hostname: str, port: int, identity: str,
             command: str | None = None) -> list[str]:
    """The flags every ssh call uses. ConnectTimeout keeps a refused port
    from hanging the wait; the remote command, when there is one, is last."""
    # ServerAlive: a session the port mapping has dropped is noticed here
    # within three minutes instead of never (the 22:23 ladder box hung
    # this machine for an hour on a socket the box had already closed).
    argv = [
        "ssh", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=5",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
        "-i", identity, "-p", str(port), f"{user}@{hostname}",
    ]
    if command is not None:
        argv.append(command)
    return argv


SSH_TRANSPORT_RC = 255


def _not_reachable(rc: int) -> bool:
    """ssh exits 255 for its own errors and passes a remote command's status
    through otherwise. That is the signal; matching stderr text was a proxy
    for it, and would misread a non-English locale as "box not suitable"."""
    return rc == SSH_TRANSPORT_RC


def verify_box(host: SshHost) -> None:
    """RUNNING_ON_GPU.md 'Before you clone -- check the box', as a function.

    A refused connection is not the same failure as a box that is up and
    missing a tool. The first means wait. The second means this offer is wrong.
    """
    checks = [
        "nvidia-smi",
        "nvcc --version",
        "ldconfig -p | grep -E 'nccl|cublas|curand|cusolver'",
    ]
    for cmd in checks:
        rc, out, err = host.run_raw(cmd)
        if rc != 0:
            _box_failed(cmd, rc, out, err)
    rc, out, err = host.run_raw(APT)
    if rc != 0:
        if _not_reachable(rc):
            raise SystemExit(f"vast: box not reachable: apt\n{err or out}")
        raise SystemExit(f"vast: apt failed: {err}")
    for cmd in ("java -version", "python3 --version"):
        rc, out, err = host.run_raw(cmd)
        if rc != 0:
            _box_failed(cmd, rc, out, err)


def _box_failed(cmd: str, rc: int, out: str, err: str) -> None:
    detail = err or out
    if _not_reachable(rc):
        raise SystemExit(f"vast: box not reachable: {cmd}\n{detail}")
    raise SystemExit(f"vast: box not suitable: {cmd} failed\n{detail}")


def verify_here(run_ids: list[str], runner=None, instance_id: int | None = None,
                deadline: int | None = None, agreement: bool = True) -> None:
    """sha256sum -c from a detached worktree of the fetched run branch.
    The caller's working tree is left alone. A mismatch names the instance
    that is still rented, when the caller knows it.

    agreement=False checks the sums only. A panel adds reports to a run
    that was judged when it was collected; the Stage 3 runs carry bf16
    captures (0.9748) from before the float32 gate, and re-gating them
    after a panel left a finished box up (2026-10-08)."""
    run = runner or subprocess.run
    saw_agree = False
    for run_id in run_ids:
        ref = f"origin/run/{run_id}"
        fetched = run(["git", "fetch", "origin", f"run/{run_id}"], cwd=ROOT)
        if fetched.returncode != 0:
            raise SystemExit(f"vast: git fetch {ref} failed")
        dest = Path(f"/tmp/oice-verify-{run_id}")
        if dest.exists():
            run(["git", "worktree", "remove", "--force", str(dest)], cwd=ROOT)
        added = run(["git", "worktree", "add", "--detach", str(dest), ref], cwd=ROOT)
        if added.returncode != 0:
            raise SystemExit(f"vast: worktree for {ref} failed")
        try:
            checked = run(
                ["sha256sum", "-c", f"eval/runs/{run_id}/SHA256SUMS"], cwd=dest)
            if checked.returncode != 0:
                reason = "sha256 mismatch"
                if instance_id is None or deadline is None:
                    raise SystemExit(
                        f"vast: verify failed on {run_id} ({reason}); the instance is still up")
                raise SystemExit(still_up(run_id, instance_id, deadline, reason))
            sums = (dest / "eval/runs" / run_id / "SHA256SUMS").read_text(encoding="utf-8")
            if not agreement or "gpu_actions.jsonl" not in sums:
                continue
            saw_agree = True
            actions = dest / "eval/runs" / run_id / "gpu_actions.jsonl"
            bins = sorted(p for p in (dest / "eval/runs" / run_id / "checkpoints").glob("*.bin") if not p.name.endswith(".train.bin"))
            if not actions.is_file() or not panel_tool.live_checkpoint_names([path.name for path in bins]):
                raise SystemExit(
                    f"vast: {run_id} lists gpu_actions.jsonl and the file is not there")
            try:
                agree.check(actions, panel_tool.default_live_checkpoint(bins))
            except SystemExit as exc:
                reason = "agreement below 99%"
                if instance_id is None or deadline is None:
                    raise SystemExit(str(exc)) from None
                raise SystemExit(
                    f"{exc}\n{still_up(run_id, instance_id, deadline, reason)}") from None
            bf16_name = "gpu_actions_bf16.jsonl"
            if bf16_name in sums:
                bf16 = dest / "eval/runs" / run_id / bf16_name
                if not bf16.is_file():
                    raise SystemExit(
                        f"vast: {run_id} lists {bf16_name} and the file is not there")
                agree.record_bf16(bf16, panel_tool.default_live_checkpoint(bins))
        finally:
            run(["git", "worktree", "remove", "--force", str(dest)], cwd=ROOT)
    if not agreement:
        return True
    if run_ids and not saw_agree:
        print("vast: no collected run carries gpu_actions.jsonl; agreement was not measured")
        return False
    return True


def fetch_origin_main() -> None:
    """Local objects have to include the tip before merge-base can answer.
    A failure here is a refusal: the alternative is renting on a guess."""
    proc = subprocess.run(
        ["git", "fetch", "origin", "refs/heads/main"],
        cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise SystemExit(f"refused before create: origin/main could not be fetched: {detail}")


def origin_main_sha() -> str:
    """The tip a fresh clone checks out. Read from the remote, not from
    this machine's HEAD, which may be unpushed."""
    proc = subprocess.run(
        ["git", "ls-remote", "origin", "refs/heads/main"],
        cwd=ROOT, capture_output=True, text=True)
    line = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not line:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise SystemExit(f"refused before create: origin/main could not be read: {detail}")
    sha = line[0].split()[0]
    if len(sha) != 40:
        raise SystemExit(f"refused before create: origin/main advertised {sha!r}")
    return sha


def is_ancestor(pin: str, tip: str) -> bool:
    """True when pin is tip or an ancestor of tip. A missing object is not."""
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", pin, tip],
        cwd=ROOT, capture_output=True, text=True)
    return proc.returncode == 0


# The box runs whatever HEAD is not. Sweeps cannot contain their own pin,
# and docs are not executed. Everything else is in scope: a must-match list
# would miss the next file. `git diff --quiet <pin> HEAD -- . ':!sweeps' ':!*.md'`
# What the box needs to match: the code. Sweep files, docs and the
# research and report records (frozen proposals, verdicts, adopted
# ladders) are not that; committing a seed's proposal mid-sweep must not
# make the next sweep's pin stale (2026-10-01).
BOX_DIFF = (".", ":!sweeps", ":!*.md", ":!eval/research", ":!eval/reports")


def head_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit("vast: git rev-parse HEAD failed")
    return proc.stdout.strip()


def pin_of(sweep_path: Path) -> str:
    return json.loads(sweep_path.read_text(encoding="utf-8")).get("base_commit") or ""


def differing_paths(pin: str, head: str) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", pin, head, "--", *BOX_DIFF],
        cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"vast: git diff {pin} {head} failed: {proc.stderr.strip()}")
    return [line for line in proc.stdout.splitlines() if line.strip()]


def dirty_box_paths() -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", *BOX_DIFF],
        cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"vast: git status failed: {proc.stderr.strip()}")
    paths = []
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        paths.append(path.strip().strip('"'))
    return paths


def refuse_unpublished(sweep_path: Path, remote_sha: str | None = None) -> str:
    """The pin has to be on origin and an ancestor of origin/main. Equality
    with the tip cannot be committed: committing the file moves the tip.
    Refuse here, before an instance exists. Returns the origin/main SHA."""
    spec = json.loads(sweep_path.read_text(encoding="utf-8"))
    wanted = spec.get("base_commit") or ""
    if not wanted:
        return ""
    if remote_sha is None:
        fetch_origin_main()
        sha = origin_main_sha()
    else:
        sha = remote_sha
    if not is_ancestor(wanted, sha):
        raise SystemExit(
            f"refused before create: base_commit {wanted} is not an ancestor of origin/main {sha}")
    return sha


def refuse_current(sweep_path: Path, origin: str = "", head: str | None = None) -> None:
    """Ancestry means the box can fetch the pin. This is whether the pin is
    the code at HEAD, outside sweeps and docs."""
    pin = pin_of(sweep_path)
    if not pin:
        return
    head = head or head_sha()
    paths = differing_paths(pin, head)
    if not paths:
        return
    origin_bit = f"; origin/main {origin}" if origin else ""
    raise SystemExit(
        f"refused before create: pin {pin} is not the code at HEAD {head}"
        f"{origin_bit}: " + ", ".join(paths))


def refuse_dirty() -> None:
    """A dirty source file is the committed copy on the box and the edit here."""
    paths = dirty_box_paths()
    if paths:
        raise SystemExit(
            "refused before create: the working tree differs from HEAD: " + ", ".join(paths))


def key_blob(text: str) -> str:
    parts = text.split()
    if len(parts) >= 2 and parts[0].startswith("ssh-"):
        return parts[1]
    return text.strip()


def find_ssh_key(rows: list, public: str) -> dict | None:
    want = key_blob(public)
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw = str(row.get("public_key") or row.get("key") or "")
        if raw and key_blob(raw) == want and row.get("id"):
            return row
    return None


def ensure_local_keypair(path: Path | None = None) -> tuple[Path, str, str]:
    """One ed25519 key outside the repo. The private half stays on this machine."""
    path = Path(path) if path is not None else KEY_PATH
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    pub = Path(str(path) + ".pub")
    if path.exists() and not pub.exists():
        raise SystemExit("vast: the sweep private key has no public half")
    if not path.exists():
        proc = subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-f", str(path),
             "-N", "", "-C", "oice-sweep"],
            capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit("vast: ssh-keygen failed")
    os.chmod(path, 0o600)
    if path.stat().st_mode & 0o077:
        raise SystemExit("vast: the sweep private key is group- or world-readable")
    public = pub.read_text(encoding="utf-8").strip()
    parts = public.split()
    if len(parts) < 2 or parts[0] != "ssh-ed25519":
        raise SystemExit("vast: the sweep key is not ed25519")
    proc = subprocess.run(
        ["ssh-keygen", "-lf", str(pub)], capture_output=True, text=True)
    fingerprint = next(
        (part for part in (proc.stdout or "").split() if part.startswith("SHA256:")), "")
    if proc.returncode != 0 or not fingerprint:
        raise SystemExit("vast: ssh-keygen did not report a fingerprint")
    return path, public, fingerprint


def release_ssh_key(api, key_id: int | None, fingerprint: str) -> None:
    """A leftover key is a standing grant. Say so, and do not fail the run."""
    if key_id is None:
        return
    try:
        api.delete_ssh_key(key_id)
    except (Exception, SystemExit) as exc:
        print(
            f"vast: SSH key {fingerprint} was not removed from the account: {exc}",
            file=sys.stderr)


def attach_or_refuse(api, public: str, fingerprint: str) -> tuple[int, bool]:
    """The key has to be on the account before an instance exists.

    The bool is true only when this call's POST created the key. Callers
    release that id and leave a key they found already attached.
    """
    found = find_ssh_key(api.ssh_keys(), public)
    created = None
    if found is None:
        created = api.create_ssh_key(public)
        found = find_ssh_key(api.ssh_keys(), public)
    if found is None:
        release_ssh_key(api, created, fingerprint)
        raise SystemExit(
            f"refused before create: SSH key {fingerprint} is not attached "
            "to the Vast account")
    return int(found["id"]), created is not None


def load_dotenv(path: Path | None = None) -> None:
    """Load VAST_API_KEY and GITHUB_PAT. Refuse a loose file before reading it."""
    path = path or (ROOT / ".env")
    if not path.is_file():
        return
    if path.stat().st_mode & 0o077:
        raise SystemExit(f"vast: refusing {path.name}: group- or world-readable")
    parsed: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name in DOTENV_KEYS and value and not os.environ.get(name):
            parsed[name] = value
    for name, value in parsed.items():
        os.environ[name] = value


def materialize_token(path: Path | None, pat: str) -> tuple[Path, bool]:
    """Return a mode-600 token file. The second value is true when we created it."""
    if path is not None:
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            raise SystemExit(f"vast: refusing {path.name}: no such token file") from None
        if mode & 0o077:
            raise SystemExit(f"vast: refusing {path.name}: group- or world-readable")
        return path, False
    if not pat or any(ch.isspace() for ch in pat.strip()):
        raise SystemExit("vast: GITHUB_PAT is not set; nothing was created")
    fd, name = tempfile.mkstemp(prefix="oice-token-")
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (pat.strip() + "\n").encode())
    finally:
        os.close(fd)
    return Path(name), True


def local_self_tests(run=None) -> None:
    """Deterministic checks before a rental. A failure here creates nothing."""
    run = run or subprocess.run
    proc = run(
        ["make", "sweep-self-test", "vast-self-test", "research-check"],
        cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit("vast: local self-tests failed; nothing was created")


def _exit_nonzero(exc: SystemExit) -> None:
    """A failed gate or sweep is a failed process. A string SystemExit
    already means status 1 to the interpreter; say so as an integer so a
    caller cannot mistake the message for success."""
    code = exc.code
    if isinstance(code, int) and code != 0:
        raise SystemExit(code) from None
    if isinstance(code, str) and code:
        print(code, file=sys.stderr)
    raise SystemExit(1) from None


def rebuild_engine_lib(runner=None) -> None:
    """Task 9.2f. verify_here loads this machine's libfice.so. Build it
    before any rental, so a library from an older observation spec fails
    here instead of after the box has finished."""
    run = runner or subprocess.run
    proc = run(["make", "-C", "engine", "lib"], cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit("vast: make -C engine lib failed; nothing was created")


def provision(sweep_path: Path, *, hours: float, token_file: Path, key: str,
              api: VastAPI | None = None, host_factory=None, run_sweep=None,
              verify=None, remote_sha: str | None = None,
              identity: Path | None = None, check_worktree: bool = True,
              ssh_probe=None, ssh_attempts: int = 60, ssh_pause: float = 10,
              min_cores: int = MIN_CORES_SMOKE,
              supersede: dict[str, str] | None = None, repeat: bool = False) -> None:
    origin = refuse_unpublished(sweep_path, remote_sha)
    refuse_current(sweep_path, origin)
    if check_worktree:
        refuse_dirty()
    if hours <= 0 or hours > MAX_HOURS:
        raise SystemExit(f"vast: hours must be in (0, {MAX_HOURS}]")
    rebuild_engine_lib()
    local_self_tests()
    api = api or VastAPI(key)
    private, public, fingerprint = ensure_local_keypair(identity)
    key_id = None
    created_key = False
    try:
        key_id, created_key = attach_or_refuse(api, public, fingerprint)
        if len(api.instances()) >= MAX_INSTANCES:
            raise SystemExit(f"vast: instance cap is {MAX_INSTANCES}")
        deadline = int(time.time() + hours * 3600)
        sweep_id = sweep_path.stem
        # The try starts before create_first. A SIGTERM in the gap after
        # create returned, or inside create after the server had an id,
        # still reaches this finally. Destroy runs before credential
        # cleanup: a SystemExit there used to skip destroy (s30a75).
        created: list[int] = []
        host = None
        live_id = None
        stage = "setup"
        error = None
        measured = None
        try:
            live_id = create_first(
                api, offers_with(api, min_cores), min_cores,
                sweep_id, deadline, public, created=created)
            instance_id = live_id
            host = _wait_host(
                api, instance_id, host_factory or SshHost, identity=str(private),
                attempts=ssh_attempts, pause=ssh_pause, probe=ssh_probe)
            # pid and started on this machine are only resumed against the
            # instance that wrote them. Smoke does not come through here.
            host.instance_id = str(instance_id)
            verify_box(host)
            pin = json.loads(sweep_path.read_text(encoding="utf-8")).get("base_commit") or ""
            _clone(host, token_file, pin)
            stage = "gate"
            rc, out, err = host.run("make gate")
            if rc != 0:
                raise SystemExit(f"vast: make gate failed on the box:\n{err or out}")
            # Patches land in build_env.sh, including the agreement dump. The
            # CUDA trainer has to be built after that, or ./puffer eval cannot
            # write gpu_actions.jsonl.
            stage = "build"
            rc, out, err = host.run("bash tools/build_env.sh")
            if rc != 0:
                raise SystemExit(f"vast: build_env failed on the box:\n{err or out}")
            rc, out, err = host.run("cd third_party/PufferLib && ./build.sh fice")
            if rc != 0:
                raise SystemExit(f"vast: ./build.sh fice failed:\n{err or out}")
            stage = "sweep"
            runner = run_sweep or sweep.run_sweep
            if supersede:
                runner(sweep_path, host=host, supersede=supersede)
            elif repeat:
                runner(sweep_path, host=host, repeat=True)
            else:
                runner(sweep_path, host=host)
            ids = _collected(sweep_id)
            stage = "verify"
            checker = verify or (
                lambda ids: verify_here(ids, instance_id=instance_id, deadline=deadline))
            measured = checker(ids)
            stage = "done"
        except BaseException as exc:
            error = exc
        finally:
            # "verify" means a checksum failed and the live instance is left
            # up so the artifacts can be fetched again. Every other exit
            # destroys every id create_first obtained. Ghosts from an offer
            # retry are destroyed even when the live one is kept.
            if stage == "verify" and live_id is not None:
                victims = [iid for iid in created if iid != live_id]
            else:
                victims = list(created)
            for iid in victims:
                try:
                    api.destroy(iid)
                except BaseException as exc:
                    print(
                        f"vast: instance {iid} was not destroyed: {exc}. "
                        "python3 tools/vast.py --reap",
                        file=sys.stderr)
                    if error is None:
                        error = exc
            if host is not None:
                try:
                    clear_push_credential(host)
                except BaseException as exc:
                    if error is None:
                        error = exc
        if error is not None:
            raise error
        if stage == "done" and measured is False:
            print("vast: no collected run carries gpu_actions.jsonl; agreement was not measured")
    finally:
        if created_key:
            release_ssh_key(api, key_id, fingerprint)


def dry_run(sweep_path: Path, api, supersede: dict[str, str] | None = None,
            repeat: bool = False) -> None:
    """Everything that can be checked without renting. Creates no instance."""
    paths = list(BOX_SWEEPS)
    if sweep_path.resolve() not in {path.resolve() for path in paths}:
        paths.append(sweep_path)
    compared = []
    named = sweep_path.resolve()
    for path in paths:
        origin = refuse_unpublished(path)
        refuse_current(path, origin)
        compared.append((pin_of(path), origin))
        spec = json.loads(path.read_text(encoding="utf-8"))
        # --supersede names arms in the sweep the user passed. The other
        # box sweeps are checked as they stand.
        extra = supersede if path.resolve() == named else None
        sweep.refuse_before_build(
            spec.get("arms") or [], repeat,
            spec.get("base_commit") or "", supersede=extra)
    refuse_dirty()
    rebuild_engine_lib()
    _private, public, fingerprint = ensure_local_keypair()
    key_id = None
    created_key = False
    try:
        key_id, created_key = attach_or_refuse(api, public, fingerprint)
    finally:
        if created_key:
            release_ssh_key(api, key_id, fingerprint)
    rc = subprocess.run(["make", "gate"], cwd=ROOT).returncode
    if rc != 0:
        raise SystemExit("vast: make gate failed; nothing was created")
    names = ", ".join(path.name for path in paths)
    pin, origin = compared[0]
    print(
        f"vast dry-run: {names} pin {pin} origin/main {origin}; "
        "trees agree outside sweeps and docs; "
        f"SSH key {fingerprint} attaches; "
        "credentials loaded; gate green; nothing created")


def smoke(*, hours: float = 1, key: str, api: VastAPI | None = None,
          host_factory=None, identity: Path | None = None,
          ssh_probe=None, ssh_attempts: int = 60, ssh_pause: float = 10) -> None:
    """Rent the cheapest acceptable offer, prove SSH and the box, destroy.

    No clone, no gate, no build, no arms. The label deadline is the cap if
    this process is killed; the instance is destroyed before this returns.
    """
    if hours <= 0 or hours > MAX_HOURS:
        raise SystemExit(f"vast: hours must be in (0, {MAX_HOURS}]")
    api = api or VastAPI(key)
    private, public, fingerprint = ensure_local_keypair(identity)
    key_id = None
    created_key = False
    try:
        key_id, created_key = attach_or_refuse(api, public, fingerprint)
        if len(api.instances()) >= MAX_INSTANCES:
            raise SystemExit(f"vast: instance cap is {MAX_INSTANCES}")
        offer = choose_offer(api.search())
        deadline = int(time.time() + hours * 3600)
        instance_id = api.create(int(offer["id"]), "smoke", deadline, public=public)
        error = None
        try:
            host = _wait_host(
                api, instance_id, host_factory or SshHost, identity=str(private),
                attempts=ssh_attempts, pause=ssh_pause, probe=ssh_probe)
            verify_box(host)
            _print_box(host)
        except BaseException as exc:
            error = exc
        finally:
            try:
                api.destroy(instance_id)
            except BaseException as exc:
                print(
                    f"vast: instance {instance_id} was not destroyed: {exc}. "
                    "python3 tools/vast.py --reap",
                    file=sys.stderr)
                if error is None:
                    error = exc
        if error is not None:
            raise error
    finally:
        if created_key:
            release_ssh_key(api, key_id, fingerprint)


def prove_shakedown_capture(host) -> None:
    """./puffer eval against the committed shakedown checkpoint.

    The check is that the file has the fields agree.replay reads. The
    replay returns the recorded action, so a rate of 1.0 is the schema,
    not a CPU/GPU agreement number.
    """
    rc, out, err = host.run("git fetch origin run/f7-shakedown")
    if rc != 0:
        raise SystemExit(f"vast: shakedown fetch failed:\n{err or out}")
    rc, out, err = host.run(
        "git checkout origin/run/f7-shakedown -- eval/runs/f7-shakedown")
    if rc != 0:
        raise SystemExit(f"vast: shakedown checkout failed:\n{err or out}")
    rc, listing, err = host.run("ls -1 eval/runs/f7-shakedown/checkpoints/*.bin")
    bins = [line.strip() for line in listing.splitlines() if line.strip().endswith(".bin")]
    live = panel_tool.live_checkpoint_names(bins)
    if rc != 0 or not live:
        raise SystemExit(f"vast: shakedown branch has no checkpoint:\n{err or listing}")
    # eval's cwd is third_party/PufferLib. A repo-relative ls path does not
    # open from there.
    ckpt = live[-1]
    if not ckpt.startswith("/"):
        ckpt = f"{host.remote_root.rstrip('/')}/{ckpt}"
    # No base commit is threaded here. capture_agreement treats that as a
    # pin without env.gas_frames and omits the flag, which is what a
    # pre-B1 shakedown ini requires. A later pin's ini has the key at 0,
    # so omitting it is still the native mask.
    path = sweep.capture_agreement(host, "f7-shakedown-capture", ckpt)
    rc, text, err = host.run(f"cat {shlex.quote(path)}")
    if rc != 0 or not text.strip():
        raise SystemExit(f"vast: capture wrote nothing:\n{err or text}")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    state = {"i": 0}

    def act(obs, mask):
        row = rows[state["i"]]
        state["i"] += 1
        if list(obs) != list(row["obs"]) or list(mask) != list(row["mask"]):
            raise SystemExit("vast: capture row is not what agree.py passes to the policy")
        return int(row["action"])

    n, rate, excluded = agree.replay(rows, act, lambda: None)
    if n + excluded != len(rows) or rate != 1.0:
        raise SystemExit(f"vast: capture file does not match the agree.py schema ({rate} n={n})")
    print(f"vast smoke-build: capture file has the agree.py schema, n={n}")


def _pull(host, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    host.get(remote, str(local))


def prove_dual_capture(host, base_commit: str = "",
                       run_id: str = "s3-obsv3-d8-s73") -> None:
    """Float32 and bf16 captures of one observation-v3 checkpoint.

    The shakedown sidecar is spec 2, and the current trainer refuses it,
    so the smoke scores a spec-3 run. The float binary is the caller's:
    smoke_build compiles it first. The float32 rate is the gate. The
    bf16 rate is printed and not gated. Scoring runs here, against this
    machine's libfice, which is the same comparison verify_here makes.
    """
    rc, out, err = host.run(f"git fetch origin run/{run_id}")
    if rc != 0:
        raise SystemExit(f"vast: {run_id} fetch failed:\n{err or out}")
    rc, out, err = host.run(
        f"git checkout origin/run/{run_id} -- eval/runs/{run_id}")
    if rc != 0:
        raise SystemExit(f"vast: {run_id} checkout failed:\n{err or out}")
    rc, listing, err = host.run(f"ls -1 eval/runs/{run_id}/checkpoints/*.bin")
    bins = [line.strip() for line in listing.splitlines() if line.strip().endswith(".bin")]
    live = panel_tool.live_checkpoint_names(bins)
    if rc != 0 or not live:
        raise SystemExit(f"vast: {run_id} has no checkpoint:\n{err or listing}")
    ckpt = live[-1]
    if not ckpt.startswith("/"):
        ckpt = f"{host.remote_root.rstrip('/')}/{ckpt}"
    float_path = sweep.capture_agreement(
        host, run_id, ckpt, base_commit,
        binary=sweep.FLOAT_BINARY, filename=sweep.AGREE_NAME)
    bf16_path = sweep.capture_agreement(
        host, run_id, ckpt, base_commit,
        binary=sweep.TRAIN_BINARY, filename=sweep.BF16_NAME)
    # The schema check reads the float32 file. Both captures use the same
    # command line apart from the binary and the output path.
    rc, text, err = host.run(f"cat {shlex.quote(float_path)}")
    if rc != 0 or not text.strip():
        raise SystemExit(f"vast: capture wrote nothing:\n{err or text}")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    state = {"i": 0}

    def act(obs, mask):
        row = rows[state["i"]]
        state["i"] += 1
        if list(obs) != list(row["obs"]) or list(mask) != list(row["mask"]):
            raise SystemExit("vast: capture row is not what agree.py passes to the policy")
        return int(row["action"])

    n, rate, excluded = agree.replay(rows, act, lambda: None)
    if n + excluded != len(rows) or rate != 1.0:
        raise SystemExit(f"vast: capture file does not match the agree.py schema ({rate} n={n})")
    print(f"vast smoke-build: capture file has the agree.py schema, n={n}")
    sidecar = ckpt[:-4] + ".json" if ckpt.endswith(".bin") else ckpt + ".json"
    with tempfile.TemporaryDirectory(prefix="oice-agree-") as tmp:
        root = Path(tmp)
        local_ckpt = root / Path(ckpt).name
        local_side = root / Path(sidecar).name
        local_float = root / sweep.AGREE_NAME
        local_bf16 = root / sweep.BF16_NAME
        _pull(host, ckpt, local_ckpt)
        _pull(host, sidecar, local_side)
        _pull(host, float_path, local_float)
        _pull(host, bf16_path, local_bf16)
        try:
            agree.check(local_float, local_ckpt)
        finally:
            agree.record_bf16(local_bf16, local_ckpt)


def smoke_build(sweep_path: Path, *, hours: float, token_file: Path, key: str,
                api: VastAPI | None = None, host_factory=None,
                identity: Path | None = None, ssh_probe=None,
                ssh_attempts: int = 60, ssh_pause: float = 10,
                clone=None, check_worktree: bool = True,
                remote_sha: str | None = None,
                prove_capture: bool = True) -> None:
    """Rent, clone the pin, compile the trainer, destroy. No arms.

    `pufferl.cu` is built only by nvcc, so this machine cannot compile it.
    The pin checks run before create: the box builds the pin, not the edit
    sitting in the working tree.
    """
    origin = refuse_unpublished(sweep_path, remote_sha)
    refuse_current(sweep_path, origin)
    if check_worktree:
        refuse_dirty()
    if hours <= 0 or hours > MAX_HOURS:
        raise SystemExit(f"vast: hours must be in (0, {MAX_HOURS}]")
    api = api or VastAPI(key)
    private, public, fingerprint = ensure_local_keypair(identity)
    key_id = None
    created_key = False
    try:
        key_id, created_key = attach_or_refuse(api, public, fingerprint)
        if len(api.instances()) >= MAX_INSTANCES:
            raise SystemExit(f"vast: instance cap is {MAX_INSTANCES}")
        offer = choose_offer(api.search())
        deadline = int(time.time() + hours * 3600)
        instance_id = api.create(int(offer["id"]), "smokebuild", deadline, public=public)
        error = None
        try:
            host = _wait_host(
                api, instance_id, host_factory or SshHost, identity=str(private),
                attempts=ssh_attempts, pause=ssh_pause, probe=ssh_probe)
            verify_box(host)
            _print_box(host)
            pin = pin_of(sweep_path)
            (clone or _clone)(host, token_file, pin)
            rc, out, err = host.run("make gate")
            if rc != 0:
                raise SystemExit(f"vast: make gate failed on the box:\n{err or out}")
            rc, out, err = host.run("cd third_party/PufferLib && ./build.sh fice")
            if rc != 0:
                raise SystemExit(f"vast: ./build.sh fice failed:\n{err or out}")
            print(f"vast smoke-build: trainer compiled on instance {instance_id}")
            rc, out, err = host.run(sweep.FLOAT_BUILD)
            if rc != 0:
                raise SystemExit(
                    f"vast: ./build.sh fice puffer_float --float failed:\n{err or out}")
            print(f"vast smoke-build: float trainer compiled on instance {instance_id}")
            if prove_capture:
                prove_dual_capture(host, base_commit=pin)
        except BaseException as exc:
            error = exc
        finally:
            try:
                api.destroy(instance_id)
            except BaseException as exc:
                print(
                    f"vast: instance {instance_id} was not destroyed: {exc}. "
                    "python3 tools/vast.py --reap",
                    file=sys.stderr)
                if error is None:
                    error = exc
        if error is not None:
            raise error
    finally:
        if created_key:
            release_ssh_key(api, key_id, fingerprint)


def _print_box(host) -> None:
    rc, out, err = host.run_raw("nvidia-smi --query-gpu=name --format=csv,noheader")
    if rc != 0:
        _box_failed("nvidia-smi", rc, out, err)
    gpu = (out or err).strip().splitlines()[0].strip()
    rc, out, err = host.run_raw("nvcc --version")
    if rc != 0:
        _box_failed("nvcc --version", rc, out, err)
    cuda = ""
    for line in (out or err).splitlines():
        if "release" in line.lower():
            cuda = line.strip()
            break
    if not cuda:
        cuda = (out or err).strip()
    print(f"vast smoke: {gpu}; {cuda}")


def _ssh_endpoints(shown: dict) -> list[tuple[str, int]]:
    """Where `ssh true` can actually land.

    vastai ssh-url uses the machine's public address and the mapped host
    port when `ports["22/tcp"]` is set. `ssh_host` is the gateway, and it
    is the fallback when that mapping is absent.
    """
    found: list[tuple[str, int]] = []
    ports = shown.get("ports") or {}
    mapped = ports.get("22/tcp") or []
    ip = shown.get("public_ipaddr")
    if ip and mapped:
        try:
            found.append((str(ip), int(mapped[0]["HostPort"])))
        except (KeyError, IndexError, TypeError, ValueError):
            pass
    host, port = shown.get("ssh_host"), shown.get("ssh_port")
    if host and port:
        pair = (str(host), int(port))
        if pair not in found:
            found.append(pair)
    return found


def _wait_host(api: VastAPI, instance_id: int, factory, attempts: int = 60,
               identity: str | None = None, pause: float = 10, probe=None):
    """Return a host only after `ssh ... true` succeeds.

    Vast fills ssh_host while the container is still scheduling. The address
    is not the connection. A probe that never succeeds names the instance
    and stops; it does not rent a replacement.
    """
    ident = identity or str(KEY_PATH)
    attach = getattr(api, "attach_instance_ssh", None)
    pub = Path(ident + ".pub")
    if attach is not None and pub.exists():
        try:
            attach(instance_id, pub.read_text().strip())
        except BaseException as exc:
            if isinstance(exc, (SystemExit, KeyboardInterrupt)):
                raise
            print(f"vast: instance {instance_id} key attach failed ({exc}); "
                  "waiting on the account key", file=sys.stderr)
    last = ""
    errors: dict[tuple[str, int], str] = {}
    attached_running = False
    for _ in range(attempts):
        shown = api.show(instance_id)
        # The attach right after create lands before the container exists.
        if (not attached_running and attach is not None and pub.exists()
                and shown.get("actual_status") == "running"):
            attached_running = True
            try:
                attach(instance_id, pub.read_text().strip())
            except BaseException as exc:
                if isinstance(exc, (SystemExit, KeyboardInterrupt)):
                    raise
                print(f"vast: instance {instance_id} key attach while running failed ({exc})",
                      file=sys.stderr)
        for hostname, port in _ssh_endpoints(shown):
            argv = ssh_argv("root", hostname, int(port), ident, "true")
            if probe is not None:
                ready = bool(probe(argv))
                detail = ""
            else:
                proc = subprocess.run(argv, capture_output=True, text=True)
                ready = proc.returncode == 0
                detail = (proc.stderr or proc.stdout or "").strip()
            if ready:
                return factory("root", hostname, int(port), "/root/oice", ident)
            if detail:
                last = detail.splitlines()[-1][:200]
                errors[(hostname, int(port))] = last
        if pause:
            time.sleep(pause)
    message = f"vast: instance {instance_id} never accepted SSH; not creating another"
    if last:
        message = f"{message}\n{last}"
    if probe is None:
        _ssh_diagnose(api, instance_id, ident, errors)
    raise SystemExit(message)


# Lines that could carry a credential never reach the console.
_SECRET = re.compile(r"token|passw|secret|api[_-]?key|authorization|bearer", re.I)
# What ssh -v says about the key exchange; the rest is noise.
_SSH_V = re.compile(
    r"Connecting to|Connection established|Authenticating to|Offering public key|"
    r"Server accepts key|Authentications that can continue|Permission denied|"
    r"Authenticated to|Connection (closed|refused|timed out)|kex_exchange|banner", re.I)
# Box state the failure turns on. show() also carries tokens; only these print.
_SHOW_FIELDS = ("actual_status", "cur_state", "intended_status", "status_msg",
                "image_uuid", "image_runtype", "ssh_host", "ssh_port",
                "public_ipaddr", "direct_port_start", "direct_port_end",
                "machine_id", "host_id", "geolocation")


def _ssh_diagnose(api, instance_id: int, ident: str, errors: dict) -> None:
    """Print, before the instance is destroyed, what the wait could not see:
    every address tried and its last error, ssh -v against each, the box's
    state, and the tail of its container and daemon log."""
    out = sys.stderr
    print(f"vast diagnose {instance_id}: addresses tried", file=out)
    for (hostname, port), err in errors.items():
        print(f"  {hostname}:{port}  {err}", file=out)
    try:
        shown = api.show(instance_id)
    except BaseException as exc:
        print(f"vast diagnose {instance_id}: show failed ({exc})", file=out)
        shown = {}
    print(f"vast diagnose {instance_id}: state", file=out)
    for name in _SHOW_FIELDS:
        if name in shown:
            print(f"  {name}: {str(shown[name])[:200]}", file=out)
    ports = shown.get("ports") or {}
    print(f"  ports 22/tcp: {ports.get('22/tcp')}  (mapped: {sorted(ports)[:12]})", file=out)
    for hostname, port in _ssh_endpoints(shown) or list(errors):
        argv = ssh_argv("root", hostname, int(port), ident, "true")
        argv.insert(1, "-v")
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            text = proc.stderr or ""
        except subprocess.TimeoutExpired:
            text = "(ssh -v timed out)"
        print(f"vast diagnose {instance_id}: ssh -v {hostname}:{port}", file=out)
        for line in text.splitlines():
            if _SSH_V.search(line) and not _SECRET.search(line):
                print(f"  {line[:200]}", file=out)
    logs = getattr(api, "request_logs", None)
    if logs is None:
        return
    try:
        text = logs(instance_id)
    except BaseException as exc:
        text = f"(request_logs failed: {exc})"
    print(f"vast diagnose {instance_id}: log tail", file=out)
    for line in text.splitlines()[-80:]:
        if not _SECRET.search(line):
            print(f"  {line[:240]}", file=out)


def checkout_pin(host, pin: str) -> None:
    """The clone's default branch is whatever main was. The pin is what runs.
    Detached HEAD is the checkout: build_env.sh, the trainer build, and
    box_collect's run/<id> branch all start from a commit, not a branch name."""
    if not pin:
        return
    rc, out, err = host.run(f"git checkout --detach {shlex.quote(pin)}")
    if rc != 0:
        raise SystemExit(f"vast: checkout of {pin} failed:\n{err or out}")
    rc, out, err = host.run("git rev-parse HEAD")
    head = out.strip()
    if rc != 0 or head != pin:
        raise SystemExit(f"vast: box HEAD {head} is not the pin {pin}")


def _clone(host: SshHost, token_file: Path, pin: str = "") -> None:
    ambient = None
    try:
        proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        if proc.returncode == 0:
            ambient = proc.stdout
    except OSError:
        ambient = None
    token = load_contents_token(token_file, ambient)
    # Probe scopes against GitHub, not against the box. A classic token is refused.
    req = urllib.request.Request("https://api.github.com/user", method="GET")
    req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert_contents_only(resp.headers.get("X-OAuth-Scopes", ""))
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"vast: the contents token was rejected by GitHub: {exc.code}") from None

    host.run_raw("mkdir -p /root")
    stage_and_put(host, "/tmp/oice-token", token + "\n", 0o600)
    stage_and_put(host, "/tmp/oice-askpass", "#!/bin/sh\ncat /tmp/oice-token\n", 0o700)
    clone = (
        "GIT_ASKPASS=/tmp/oice-askpass GIT_TERMINAL_PROMPT=0 "
        "git clone https://x-access-token@github.com/thehon/oice.git /root/oice"
    )
    rc, out, err = host.run_raw(clone)
    if rc != 0:
        host.run_raw("rm -f /tmp/oice-token /tmp/oice-askpass")
        raise SystemExit(f"vast: clone failed: {err or out}")
    install_push_credential(host, token)
    checkout_pin(host, pin)
    rc, out, err = host.run("make fetch && make venv")
    if rc != 0:
        raise SystemExit(f"vast: fetch or venv failed: {err or out}")


def _collected(sweep_id: str) -> list[str]:
    path = ROOT / "sweeps" / f"{sweep_id}.jsonl"
    if not path.is_file():
        raise SystemExit(f"vast: {path} has no rows to verify")
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "collected":
            ids.append(row["run_id"])
    if not ids:
        raise SystemExit("vast: no arm collected")
    return ids


def _reap_main(api: VastAPI) -> None:
    killed = reap(api.instances(), time.time(), api.destroy)
    for instance_id in killed:
        print(f"reaped {instance_id}")
    print(f"{len(killed)} reaped")


def prove_trainer_detaches() -> None:
    """The script start_trainer sends, through a captured pipe, as SSH waits.
    sleep 20 must leave this function in a few seconds, and the sentinel
    must still be absent until that sleep finishes."""
    work = Path(tempfile.mkdtemp(prefix="oice-launch-"))
    console = work / "console"
    sentinel = work / "sentinel"
    proc = subprocess.Popen(
        [sys.executable, "-c", TRAINER_LAUNCH, "sleep 20",
         str(console), str(sentinel), str(work)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            raise SystemExit("vast self-test: trainer launch blocked on the captured pipe")
        if proc.returncode != 0 or not (out or "").strip().isdigit():
            raise SystemExit(f"vast self-test: trainer launch said {out!r} {err!r}")
        if sentinel.exists():
            raise SystemExit("vast self-test: sentinel existed before sleep 20 finished")
        deadline = time.time() + 25
        while time.time() < deadline:
            if sentinel.is_file() and sentinel.read_text(encoding="utf-8").strip() == "0":
                return
            time.sleep(0.2)
        raise SystemExit("vast self-test: sentinel was not 0 after sleep 20")
    finally:
        if not (sentinel.is_file() and sentinel.read_text(encoding="utf-8").strip() == "0"):
            subprocess.run(["pkill", "-f", str(sentinel)], check=False)


def _scripted_api(key: str, responses: list[tuple[int, str]]):
    """opener answers each call with (status, body). 200 is a JSON body.
    Anything else is an HTTPError. Sleeps are recorded and not waited."""
    sleeps: list[float] = []
    cursor = {"n": 0}

    class _Body:
        def __init__(self, text: str):
            self._text = text.encode()

        def read(self):
            return self._text

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def opener(req, timeout=60):
        del timeout
        status, text = responses[cursor["n"]]
        cursor["n"] += 1
        if status == 200:
            return _Body(text)
        raise urllib.error.HTTPError(
            req.full_url, status, "err", email.message.Message(), io.BytesIO(text.encode()))

    return VastAPI(key, opener=opener, sleep=sleeps.append), sleeps


def _rate_limit_self_test() -> None:
    key = "vast-self-test-key"
    limited = json.dumps({"error": "HTTPTooManyRequests", "retry_after": 2})
    api, sleeps = _scripted_api(key, [(429, limited), (200, '{"ok": 1}')])
    if api.request("GET", "/api/v0/ssh/") != {"ok": 1} or sleeps != [2]:
        raise SystemExit(f"vast self-test: one 429 then 200 slept {sleeps}")
    burst = json.dumps({"error": "HTTPTooManyRequests", "retry_after": 1, "note": key})
    api, sleeps = _scripted_api(key, [(429, burst)] * 4)
    try:
        api.request("DELETE", "/api/v0/instances/9/")
    except SystemExit as exc:
        text = str(exc)
        if "vast: DELETE /api/v0/instances/9/ failed: 429" not in text or sleeps != [1, 1, 1]:
            raise SystemExit(f"vast self-test: four 429s said {exc}; slept {sleeps}") from None
        if key in text or "[redacted]" not in text:
            raise SystemExit("vast self-test: a 429 body leaked the key")
    else:
        raise SystemExit("vast self-test: four 429s were accepted")
    slow = json.dumps({"error": "HTTPTooManyRequests", "retry_after": 60})
    api, sleeps = _scripted_api(key, [(429, slow), (200, '{"ok": 1}')])
    if api.request("PUT", "/api/v0/asks/1/") != {"ok": 1} or sleeps != [10]:
        raise SystemExit(f"vast self-test: retry_after 60 slept {sleeps}")
    api, sleeps = _scripted_api(key, [(404, "{}")])
    if api.request("GET", "/api/v0/ssh/", missing_ok=True) != [] or sleeps:
        raise SystemExit(f"vast self-test: a 404 slept {sleeps}")


def self_test() -> None:
    """No network. Caps, the reaper, credential placement, and destroy ordering."""
    _rate_limit_self_test()
    if parse_label("oice:f7-17c:100") != ("f7-17c", 100):
        raise SystemExit("vast self-test: label parse")
    if parse_label("not-ours") is not None:
        raise SystemExit("vast self-test: a foreign label was parsed")
    log = []
    killed = reap(
        [{"id": 1, "label": "oice:f7-17c:10"},
         {"id": 2, "label": "oice:f7-17c:99999"},
         {"id": 3, "label": "someone-else"}],
        now=100, destroy=lambda i: log.append(i))
    if killed != [1] or log != [1]:
        raise SystemExit(f"vast self-test: reap killed {killed}")
    try:
        choose_offer([{"id": 7, "type": "ondemand", "cpu_cores_effective": 4,
                       "cuda_max_good": 12, "compute_cap": 8.6, "dph_total": 0.1}])
    except SystemExit as exc:
        if "no on-demand" not in str(exc):
            raise
    else:
        raise SystemExit("vast self-test: a 4-vCPU offer was accepted")
    many = [
        {"id": 20, "type": "ondemand", "cpu_cores_effective": 20, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.05},
        {"id": 36, "type": "ondemand", "cpu_cores_effective": 36, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.09},
    ]
    class _GoneOnce:
        def __init__(self):
            self.tried = []
        def create(self, offer_id, sweep_id, deadline, public=None):
            self.tried.append(offer_id)
            if len(self.tried) == 1:
                raise SystemExit("vast: PUT /api/v0/asks/1/ failed: 400 no_such_ask")
            return 99
    gone = _GoneOnce()
    if create_first(gone, many, MIN_CORES_SMOKE, "s", 0, None) != 99 or len(set(gone.tried)) != 2:
        raise SystemExit(f"vast self-test: create_first did not skip a gone offer: {gone.tried}")
    if choose_offer(many)["id"] != 20:
        raise SystemExit("vast self-test: the smoke floor did not take the cheapest box")
    if choose_offer(many, MIN_CORES_LADDER)["id"] != 36:
        raise SystemExit("vast self-test: the ladder floor did not take the 36-core box")
    # Renting cores: a Broadwell Xeon is skipped however cheap, and among
    # the rest the cheapest per thread-GHz wins, not the cheapest.
    generations = [
        {"id": 1, "type": "ondemand", "cpu_cores_effective": 36, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.089, "cpu_name": "Xeon® E5-2686 v4", "cpu_ghz": 2.3},
        {"id": 2, "type": "ondemand", "cpu_cores_effective": 36.6, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.117, "cpu_name": "AMD EPYC 7C13 64-Core Processor", "cpu_ghz": 3.72},
        {"id": 3, "type": "ondemand", "cpu_cores_effective": 32, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.214, "cpu_name": "Xeon® Gold 6234", "cpu_ghz": 4.0},
        {"id": 4, "type": "ondemand", "cpu_cores_effective": 128, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.404, "cpu_name": "AMD EPYC 7702 64-Core Processor", "cpu_ghz": 2.18},
    ]
    if choose_offer(generations, MIN_CORES_LADDER)["id"] != 2:
        raise SystemExit(f"vast self-test: renting cores chose {choose_offer(generations, MIN_CORES_LADDER)['id']}")
    if choose_offer(generations)["id"] != 1:
        raise SystemExit("vast self-test: a smoke did not take the cheapest box")
    # Renting cores: the fastest box under the price cap wins, threads
    # count up to the ladder's 60 jobs, a mining card is skipped, and a
    # faster box over the cap is not rented.
    fast = generations + [
        {"id": 5, "type": "ondemand", "cpu_cores_effective": 64, "cuda_max_good": 12.8,
         "compute_cap": 8.9, "dph_total": 0.47, "cpu_name": "AMD EPYC 7Y83 64-Core Processor",
         "cpu_ghz": 3.54, "gpu_name": "RTX 4090"},
        {"id": 6, "type": "ondemand", "cpu_cores_effective": 128, "cuda_max_good": 12.8,
         "compute_cap": 8.0, "dph_total": 0.40, "cpu_name": "AMD EPYC 9754 128-Core Processor",
         "cpu_ghz": 3.6, "gpu_name": "CMP 170HX"},
        {"id": 7, "type": "ondemand", "cpu_cores_effective": 384, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 1.17, "cpu_name": "AMD EPYC 9K84 96-Core Processor",
         "cpu_ghz": 3.7, "gpu_name": "RTX 3060"},
        {"id": 8, "type": "ondemand", "cpu_cores_effective": 128, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.70, "cpu_name": "AMD EPYC 7702 64-Core Processor",
         "cpu_ghz": 3.54, "gpu_name": "A100 PCIE"},
    ]
    fast.append({"id": 9, "type": "ondemand", "cpu_cores_effective": 32, "cuda_max_good": 12.8,
                 "compute_cap": 8.9, "dph_total": 0.46, "cpu_name": "Threadripper PRO 5995WX",
                 "cpu_ghz": 7.03, "gpu_name": "RTX 4090"})
    if choose_offer(fast, MIN_CORES_LADDER)["id"] != 5:
        raise SystemExit(f"vast self-test: the fast ladder box was {choose_offer(fast, MIN_CORES_LADDER)['id']}")
    by_id = {offer["id"]: offer for offer in fast}
    if choose_offer([by_id[8]], MIN_CORES_LADDER)["id"] != 8:
        raise SystemExit("vast self-test: one offer under the cap was not taken")
    if choose_offer([by_id[7]], MIN_CORES_LADDER)["id"] != 7:
        raise SystemExit("vast self-test: with nothing under the cap there was no fallback")
    try:
        choose_offer(generations[:1], MIN_CORES_LADDER)
    except SystemExit:
        pass
    else:
        raise SystemExit("vast self-test: a Broadwell box was rented for a ladder")
    try:
        choose_offer(many[:1], MIN_CORES_LADDER)
    except SystemExit as exc:
        if f"{MIN_CORES_LADDER} vCPU" not in str(exc):
            raise SystemExit(f"vast self-test: the core floor refusal said {exc}")
    else:
        raise SystemExit("vast self-test: a 20-core box was rented for a ladder")
    offer = choose_offer([
        {"id": 1, "type": "ondemand", "cpu_cores_effective": 32, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.4},
        {"id": 2, "type": "bid", "cpu_cores_effective": 32, "cuda_max_good": 12.8,
         "compute_cap": 8.6, "dph_total": 0.01},
        {"id": 3, "type": "ondemand", "cpu_cores_effective": 16, "cuda_max_good": 12.0,
         "compute_cap": 7.5, "dph_total": 0.05},
    ])
    if offer["id"] != 1:
        raise SystemExit(f"vast self-test: chose {offer['id']}")
    scaled = choose_offer([
        {"id": 4, "type": "ondemand", "cpu_cores_effective": 16, "cuda_max_good": 13,
         "compute_cap": 750, "dph_total": 0.01},
        {"id": 5, "type": "ondemand", "cpu_cores_effective": 8, "cuda_max_good": 13,
         "compute_cap": 860, "dph_total": 0.2},
    ])
    if scaled["id"] != 5:
        raise SystemExit(f"vast self-test: a compute_cap of 750 was treated as Ampere ({scaled['id']})")
    body = create_body("f7-17c", 123)
    if body["image"] != IMAGE or body["runtype"] != "ssh_direct" or "env" in body:
        raise SystemExit(f"vast self-test: create body {body}")
    if IMAGE != "vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu24.04" or "latest" in IMAGE:
        raise SystemExit(f"vast self-test: IMAGE is not the pinned ssh image ({IMAGE})")
    if "VAST" in json.dumps(body):
        raise SystemExit("vast self-test: the create body carries a key")
    good = {"id": 1, "type": "ondemand", "cpu_cores_effective": 64, "cuda_max_good": 12.8,
            "compute_cap": 8.9, "dph_total": 0.5, "machine_id": 1}
    bad = dict(good, id=2, dph_total=0.1, machine_id=next(iter(BAD_MACHINES)))
    if choose_offer([bad, good])["id"] != 1:
        raise SystemExit("vast self-test: an offer on a BAD_MACHINES host was chosen")
    keyed = create_body("f7-17c", 123, "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIabc oice-sweep")
    if "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIabc oice-sweep" not in keyed.get("onstart", ""):
        raise SystemExit(f"vast self-test: onstart does not write the key: {keyed}")
    try:
        onstart_for("ssh-ed25519 AAAA x; rm -rf /")
    except SystemExit:
        pass
    else:
        raise SystemExit("vast self-test: onstart accepted a key line with shell in it")
    try:
        assert_contents_only("repo, workflow, gist")
    except SystemExit as exc:
        if "scopes" not in str(exc):
            raise
    else:
        raise SystemExit("vast self-test: a classic token was accepted")
    assert_contents_only("")
    try:
        load_contents_token(Path("/dev/null"), None)
    except SystemExit:
        pass
    else:
        raise SystemExit("vast self-test: an empty token was accepted")
    token = "ghs_contents_only_example"
    seen = []
    puts = {}

    class FakeHost(SshHost):
        def __init__(self):
            self.remote_root = "/root/oice"
            self.user, self.hostname, self.port = "root", "box", 22

        def run_raw(self, cmd: str):
            seen.append(cmd)
            if token in cmd or "VAST_API_KEY" in cmd:
                raise SystemExit("vast self-test: a secret reached an SSH command")
            return 0, "", ""

        def put(self, local: str, remote: str) -> None:
            text = Path(local).read_text(encoding="utf-8")
            seen.append(f"put {remote}")
            puts[remote] = text
            if remote == "/tmp/oice-token" and token not in text:
                raise SystemExit("vast self-test: the token file did not hold the token")
            if remote != "/tmp/oice-token" and token in text:
                raise SystemExit("vast self-test: the token was written somewhere else")

    src = Path(__file__).read_text(encoding="utf-8").split("def self_test", 1)[0]
    bad_user = "x-access-token" + ":"
    if bad_user in src or "git remote set-url" in src or 'f"/tmp{remote}"' in src:
        raise SystemExit("vast self-test: credential url or /tmp-prefix staging is back")
    bad = Path("/tmp/tmp/oice-token")
    if bad.parent.exists():
        raise SystemExit("vast self-test: /tmp/tmp exists; the path bug would be hidden")
    try:
        os.open(bad, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    except FileNotFoundError:
        pass
    else:
        raise SystemExit("vast self-test: O_CREAT created a missing parent")
    host = FakeHost()
    stage_and_put(host, "/tmp/oice-token", token + "\n", 0o600)
    install_push_credential(host, token)
    if any(token in cmd or bad_user in cmd for cmd in seen):
        raise SystemExit("vast self-test: the token was in an SSH argv")
    ident = puts.get("/tmp/oice-git-ident.sh", "")
    if "core.askPass /tmp/oice-askpass" not in ident or token in ident:
        raise SystemExit("vast self-test: askpass was not configured without the token")
    staged = [item for item in seen if item.startswith("put ")]
    if "/tmp/oice-askpass" not in " ".join(staged):
        raise SystemExit(f"vast self-test: askpass was not staged: {seen}")
    clear_push_credential(host)
    if not any(cmd.startswith("rm -f /tmp/oice-token") for cmd in seen):
        raise SystemExit(f"vast self-test: the token file was not deleted: {seen}")
    msg = still_up("arm", 42, 1_700_000_000, "sha256 mismatch")
    if "42" not in msg or "2023-11-14T22:13Z" not in msg or "python3 tools/vast.py --reap" not in msg:
        raise SystemExit(f"vast self-test: mismatch message {msg}")

    class Check:
        def __call__(self, cmd, cwd=None):
            class Done:
                returncode = 1 if cmd[:1] == ["sha256sum"] else 0
            return Done()

    try:
        verify_here(["arm"], runner=Check(), instance_id=42, deadline=1_700_000_000)
    except SystemExit as exc:
        if str(exc) != msg:
            raise SystemExit(f"vast self-test: verify said {exc}")
    else:
        raise SystemExit("vast self-test: a checksum failure was accepted")

    def _agree_rows(n_hit: int, n_miss: int) -> str:
        lines = [
            json.dumps({"reset": 0, "obs": [0.0], "mask": [1, 1], "action": 0})
            for _ in range(n_hit)
        ]
        lines.extend(
            json.dumps({"reset": 0, "obs": [0.0], "mask": [1, 1], "action": 1})
            for _ in range(n_miss)
        )
        return "\n".join(lines) + "\n"

    def _plant_run(dest: Path, run_id: str, float_text: str, bf16_text: str) -> None:
        run_dir = dest / "eval" / "runs" / run_id
        ckpt = run_dir / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "final.bin").write_bytes(b"checkpoint")
        (run_dir / "gpu_actions.jsonl").write_text(float_text, encoding="utf-8")
        (run_dir / "gpu_actions_bf16.jsonl").write_text(bf16_text, encoding="utf-8")
        (run_dir / "SHA256SUMS").write_text(
            f"aa  eval/runs/{run_id}/gpu_actions.jsonl\n"
            f"bb  eval/runs/{run_id}/gpu_actions_bf16.jsonl\n",
            encoding="utf-8")

    class Plant:
        def __init__(self, specs: dict):
            self.specs = specs

        def __call__(self, cmd, cwd=None):
            class Done:
                returncode = 0
            if cmd[:3] == ["git", "worktree", "remove"]:
                dest = Path(cmd[-1])
                if dest.exists():
                    import shutil
                    shutil.rmtree(dest)
                return Done()
            if cmd[:3] == ["git", "worktree", "add"]:
                dest = Path(cmd[4])
                run_id = dest.name.removeprefix("oice-verify-")
                _plant_run(dest, run_id, *self.specs[run_id])
                return Done()
            return Done()

    def policy_check(actions, checkpoint):
        rows = [
            json.loads(line)
            for line in Path(actions).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n, rate, excluded = agree.replay(rows, lambda obs, mask: 0, lambda: None)
        agree.report(n, rate, excluded)

    def policy_record(actions, checkpoint):
        rows = [
            json.loads(line)
            for line in Path(actions).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n, rate, excluded = agree.replay(rows, lambda obs, mask: 0, lambda: None)
        agree.report_bf16(n, rate, excluded)

    saved_check, saved_record = agree.check, agree.record_bf16
    agree.check = policy_check
    agree.record_bf16 = policy_record
    try:
        printed = io.StringIO()
        old_out = sys.stdout
        sys.stdout = printed
        try:
            verify_here(
                ["float-pass"],
                runner=Plant({"float-pass": (_agree_rows(4, 0), _agree_rows(97, 3))}),
                instance_id=42, deadline=1_700_000_000)
        finally:
            sys.stdout = old_out
        text = printed.getvalue()
        if "CPU/GPU agreement 1.0000 n=4" not in text:
            raise SystemExit(f"vast self-test: float32 line missing ({text!r})")
        if "CPU/GPU agreement (bf16, not gated) 0.9700 n=100" not in text:
            raise SystemExit(f"vast self-test: bf16 line missing ({text!r})")
        discarded = io.StringIO()
        sys.stdout = discarded
        try:
            verify_here(
                ["float-fail"],
                runner=Plant({"float-fail": (_agree_rows(97, 3), _agree_rows(97, 3))}),
                instance_id=42, deadline=1_700_000_000)
        except SystemExit as exc:
            failed = str(exc)
            if "sha256" in failed or "0.9700" not in failed or "agreement below 99%" not in failed:
                raise SystemExit(f"vast self-test: a low float32 agreement said {exc}")
            if "verify failed on float-fail" not in failed:
                raise SystemExit(f"vast self-test: still-up did not name the run ({exc})")
        else:
            raise SystemExit("vast self-test: float32 agreement 0.97 was accepted")
        finally:
            sys.stdout = old_out
    finally:
        agree.check = saved_check
        agree.record_bf16 = saved_record

    order = []
    global rebuild_engine_lib, local_self_tests
    real_rebuild = rebuild_engine_lib
    real_preflight = local_self_tests
    local_self_tests = lambda run=None: None

    class LibFail:
        def __call__(self, cmd, cwd=None):
            class Done:
                returncode = 1
            if list(cmd) != ["make", "-C", "engine", "lib"] or cwd != ROOT:
                raise SystemExit(f"vast self-test: lib rebuild ran {cmd!r} cwd {cwd}")
            return Done()

    try:
        real_rebuild(runner=LibFail())
    except SystemExit as exc:
        if str(exc) != "vast: make -C engine lib failed; nothing was created":
            raise SystemExit(f"vast self-test: a failed lib build said {exc}")
    else:
        raise SystemExit("vast self-test: a failed lib build was accepted")

    def recording_rebuild(runner=None):
        order.append("lib")
        if runner is not None:
            real_rebuild(runner)

    rebuild_engine_lib = recording_rebuild
    import inspect
    prov_src = inspect.getsource(provision)
    dry_src = inspect.getsource(dry_run)
    if "rebuild_engine_lib()" not in prov_src or prov_src.find("rebuild_engine_lib()") > prov_src.find("create_first("):
        raise SystemExit("vast self-test: provision builds lib after create")
    if "local_self_tests()" not in prov_src or prov_src.find("local_self_tests()") > prov_src.find("create_first("):
        raise SystemExit("vast self-test: local self-tests run after create")
    if "rebuild_engine_lib()" not in dry_src or dry_src.find("rebuild_engine_lib()") > dry_src.find('"gate"'):
        raise SystemExit("vast self-test: dry-run does not build lib before gate")

    class OrderAPI:
        def instances(self):
            return []

        def search(self):
            return [{"id": 9, "type": "ondemand", "cpu_cores_effective": 32,
                     "cuda_max_good": 12.8, "compute_cap": 8.6, "dph_total": 0.2}]

        def create(self, offer_id, sweep_id, deadline, public=None):
            order.append("create")
            return 42

        def show(self, instance_id):
            return {"ssh_host": "ssh.example", "ssh_port": 22}

        def destroy(self, instance_id):
            order.append("destroy")

        def ssh_keys(self):
            return [dict(row) for row in account_keys]

        def create_ssh_key(self, public):
            account_keys.append({"id": 7, "public_key": public, "key": public})
            return 7

        def delete_ssh_key(self, key_id):
            order.append(f"delete-key {key_id}")
            account_keys[:] = [
                row for row in account_keys if int(row["id"]) != int(key_id)]

    account_keys = []

    def factory(*args):
        order.append("ssh")
        return FakeHost()

    def fail_setup(path, host=None):
        order.append("sweep")
        raise SystemExit("sweep blew up")

    pinned = json.loads((ROOT / "sweeps" / "f7-17a.json").read_text(encoding="utf-8"))["base_commit"]
    tip = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    ancestor_sweep = ROOT / "sweeps" / "f7-31-ancestor.json"
    ancestor_sweep.write_text(json.dumps({"base_commit": pinned, "arms": []}) + "\n", encoding="utf-8")
    try:
        refuse_unpublished(ancestor_sweep, remote_sha=tip)
    except SystemExit as exc:
        raise SystemExit(f"vast self-test: an ancestor pin was refused ({exc})") from None
    finally:
        ancestor_sweep.unlink(missing_ok=True)
    if not is_ancestor(pinned, tip):
        raise SystemExit("vast self-test: the ancestor check disagreed with itself")

    class PinHost:
        def __init__(self, head: str | None = None):
            self.commands = []
            self.head = head

        def run(self, cmd: str):
            self.commands.append(cmd)
            if cmd.startswith("git checkout --detach "):
                if self.head is None:
                    self.head = cmd.split()[-1]
                return 0, "", ""
            if "rev-parse" in cmd:
                return 0, (self.head or "") + "\n", ""
            return 0, "", ""

    pin_host = PinHost()
    checkout_pin(pin_host, pinned)
    if pin_host.head != pinned or not any(cmd.startswith("git checkout --detach") for cmd in pin_host.commands):
        raise SystemExit(f"vast self-test: pin was not checked out ({pin_host.commands})")
    try:
        checkout_pin(PinHost(head="0" * 40), pinned)
    except SystemExit as exc:
        text = str(exc)
        if pinned not in text or "0" * 40 not in text:
            raise SystemExit(f"vast self-test: HEAD mismatch said {exc}")
    else:
        raise SystemExit("vast self-test: a box HEAD other than the pin was accepted")

    try:
        provision(ROOT / "sweeps" / "f7-17a.json", hours=1, token_file=Path("/dev/null"),
                  key="test-key", api=OrderAPI(), remote_sha="0" * 40)
    except SystemExit as exc:
        text = str(exc)
        if "refused before create" not in text or pinned not in text or "0" * 40 not in text:
            raise SystemExit(f"vast self-test: unpublished pin said {exc}")
    else:
        raise SystemExit("vast self-test: an unpublished pin was accepted")
    if order:
        raise SystemExit(f"vast self-test: an instance was created for a bad pin ({order})")

    local_head = head_sha()
    old_pin = "072c1cb088e87ad08d9117fdb3a6e599ce834d26"
    stale = ROOT / "sweeps" / "f7-34-stale.json"
    stale.write_text(json.dumps({"base_commit": old_pin, "arms": []}) + "\n", encoding="utf-8")
    try:
        try:
            provision(stale, hours=1, token_file=Path("/dev/null"),
                      key="test-key", api=OrderAPI(), remote_sha=local_head)
        except SystemExit as exc:
            text = str(exc)
            if "tools/box_collect.py" not in text or old_pin not in text or local_head not in text:
                raise SystemExit(f"vast self-test: a stale pin said {exc}")
            if "PHASE7.md" in text:
                raise SystemExit(f"vast self-test: a doc was treated as code ({exc})")
        else:
            raise SystemExit("vast self-test: a pin older than HEAD was accepted")
        if order:
            raise SystemExit(f"vast self-test: create ran for a stale pin ({order})")
    finally:
        stale.unlink(missing_ok=True)

    live = ROOT / "sweeps" / "f7-34-live.json"
    live_spec = json.loads((ROOT / "sweeps" / "f7-17a.json").read_text(encoding="utf-8"))
    live_spec["base_commit"] = local_head
    live.write_text(json.dumps(live_spec) + "\n", encoding="utf-8")
    try:
        refuse_current(live, local_head)
    except SystemExit as exc:
        live.unlink(missing_ok=True)
        raise SystemExit(f"vast self-test: a pin at HEAD was refused ({exc})") from None
    leaked = [path for path in dirty_box_paths() if path.endswith(".md") or path.startswith("sweeps/")]
    if leaked:
        live.unlink(missing_ok=True)
        raise SystemExit(f"vast self-test: allow-list leaked {leaked}")

    key_dir = Path(tempfile.mkdtemp(prefix="oice-key-"))
    identity = key_dir / "vast_ed25519"

    class Naked(OrderAPI):
        def ssh_keys(self):
            return []

        def create_ssh_key(self, public):
            return 9

    try:
        provision(live, hours=1, token_file=Path("/dev/null"),
                  key="test-key", api=Naked(), identity=identity, remote_sha=local_head,
                  check_worktree=False)
    except SystemExit as exc:
        text = str(exc)
        if "refused before create" not in text or "SHA256:" not in text:
            raise SystemExit(f"vast self-test: missing key said {exc}")
    else:
        raise SystemExit("vast self-test: a missing SSH key was accepted")
    if "create" in order:
        raise SystemExit(f"vast self-test: create ran without a key ({order})")
    order.clear()
    public = (key_dir / "vast_ed25519.pub").read_text(encoding="utf-8").strip()
    account_keys.append({"id": 3, "public_key": public, "key": public})
    found_id, created_by_us = attach_or_refuse(OrderAPI(), public, "SHA256:already")
    if created_by_us or found_id != 3:
        raise SystemExit(
            f"vast self-test: an existing key looked new ({found_id}, {created_by_us})")
    if any(str(item).startswith("delete-key") for item in order):
        raise SystemExit(f"vast self-test: a pre-existing key was deleted ({order})")
    if not any(int(row["id"]) == 3 for row in account_keys):
        raise SystemExit("vast self-test: a pre-existing key disappeared")
    account_keys.clear()
    order.clear()

    def broken_lib(runner=None):
        raise SystemExit("vast: make -C engine lib failed; nothing was created")

    rebuild_engine_lib = broken_lib
    try:
        provision(live, hours=1, token_file=Path("/dev/null"),
                  key="test-key", api=OrderAPI(), identity=identity,
                  remote_sha=local_head, check_worktree=False)
    except SystemExit as exc:
        if "make -C engine lib failed" not in str(exc):
            raise SystemExit(f"vast self-test: a failed lib build provisioned with {exc}")
    else:
        raise SystemExit("vast self-test: a failed lib build provisioned")
    if "create" in order:
        raise SystemExit(f"vast self-test: a failed lib build created an instance ({order})")
    rebuild_engine_lib = recording_rebuild
    order.clear()

    try:
        provision(live, hours=1, token_file=Path("/dev/null"),
                  key="test-key", api=OrderAPI(), host_factory=factory,
                  run_sweep=fail_setup, verify=lambda ids: order.append("verify"),
                  remote_sha=local_head, identity=identity, check_worktree=False,
                  ssh_probe=lambda _argv: True)
    except SystemExit as exc:
        if "blew up" not in str(exc) and "contents-token" not in str(exc):
            # verify_box runs before the token load and will call run_raw.
            # FakeHost.run_raw returns 0, so apt and checks pass, then _clone
            # reads /dev/null and refuses. destroy must still have run.
            if "destroy" not in order:
                raise SystemExit(f"vast self-test: destroy did not run ({order}) after {exc}")
    if "destroy" not in order:
        raise SystemExit(f"vast self-test: destroy missing from {order}")
    if "lib" not in order or order.index("lib") > order.index("create"):
        raise SystemExit(f"vast self-test: lib was not built before the rental ({order})")
    if not any(str(item).startswith("delete-key") for item in order):
        raise SystemExit(f"vast self-test: a key this run created was kept ({order})")

    order.clear()

    class BoomAPI(OrderAPI):
        def destroy(self, instance_id):
            order.append("destroy")
            raise RuntimeError(f"api down {instance_id}")

    def no_ssh(*_args):
        raise SystemExit("no ssh")

    err_buf = io.StringIO()
    old_err = sys.stderr
    sys.stderr = err_buf
    try:
        try:
            provision(live, hours=1, token_file=Path("/dev/null"),
                      key="test-key", api=BoomAPI(), host_factory=no_ssh,
                      run_sweep=fail_setup, verify=lambda ids: None,
                      remote_sha=local_head, identity=identity, check_worktree=False,
                      ssh_probe=lambda _argv: True)
        except SystemExit as exc:
            if str(exc) != "no ssh":
                raise SystemExit(f"vast self-test: destroy replaced the original ({exc})")
        else:
            raise SystemExit("vast self-test: a failed wait was accepted")
    finally:
        sys.stderr = old_err
    if "42" not in err_buf.getvalue() or "--reap" not in err_buf.getvalue():
        raise SystemExit(f"vast self-test: destroy failure hid the id: {err_buf.getvalue()!r}")
    for item in key_dir.iterdir():
        item.unlink()
    key_dir.rmdir()

    order.clear()
    script = ROOT / "tools" / "build_env.sh"
    script_bytes = script.read_bytes()
    try:
        script.write_bytes(script_bytes + b"\n# vast self-test\n")
        if "tools/build_env.sh" not in dirty_box_paths():
            raise SystemExit("vast self-test: a dirty tools/build_env.sh was not listed")
        try:
            provision(live, hours=1, token_file=Path("/dev/null"),
                      key="test-key", api=OrderAPI(), remote_sha=local_head)
        except SystemExit as exc:
            if "tools/build_env.sh" not in str(exc):
                raise SystemExit(f"vast self-test: a dirty script said {exc}")
        else:
            raise SystemExit("vast self-test: a dirty tools/build_env.sh was accepted")
        if "create" in order:
            raise SystemExit(f"vast self-test: create ran on a dirty tree ({order})")
    finally:
        script.write_bytes(script_bytes)
    doc = ROOT / "PHASE7.md"
    doc_bytes = doc.read_bytes()
    try:
        doc.write_bytes(doc_bytes + b"\n")
        if "PHASE7.md" in dirty_box_paths():
            raise SystemExit("vast self-test: a dirty PHASE7.md was treated as code")
    finally:
        doc.write_bytes(doc_bytes)

    order.clear()
    probes = {"left": 2, "argv": []}

    def flaky(argv):
        probes["argv"].append(list(argv))
        if probes["left"]:
            probes["left"] -= 1
            return False
        return True

    class AddressAPI:
        def show(self, instance_id):
            return {"ssh_host": "ssh.example", "ssh_port": 15850}

    opened = []

    def opened_factory(*args):
        opened.append(args)
        return object()

    probe_key = "/tmp/oice-sweep-private-key"
    _wait_host(AddressAPI(), 42, opened_factory, attempts=5, identity=probe_key,
               pause=0, probe=flaky)
    if probes["left"] != 0 or len(probes["argv"]) != 3 or len(opened) != 1:
        raise SystemExit(
            f"vast self-test: probe returned early ({probes['left']}, {len(probes['argv'])}, {opened})")
    sample = probes["argv"][0]
    if "-i" not in sample or "IdentitiesOnly=yes" not in sample or "ConnectTimeout=5" not in sample:
        raise SystemExit(f"vast self-test: probe flags {sample}")
    if sample[-1] != "true" or probe_key in sample[-1]:
        raise SystemExit(f"vast self-test: probe command {sample}")

    class MappedAPI:
        def show(self, instance_id):
            return {
                "public_ipaddr": "203.0.113.5",
                "ports": {"22/tcp": [{"HostPort": "40000"}]},
                "ssh_host": "ssh.example",
                "ssh_port": 22,
            }

    dialed = []

    def take_direct(argv):
        dialed.append(argv[-2])
        return "203.0.113.5" in argv[-2]

    _wait_host(MappedAPI(), 42, opened_factory, attempts=2, identity=probe_key,
               pause=0, probe=take_direct)
    if dialed[:1] != ["root@203.0.113.5"] or len(opened) != 2:
        raise SystemExit(f"vast self-test: the mapped port was not probed ({dialed}, {opened})")

    def never(_argv):
        return False

    try:
        provision(live, hours=1, token_file=Path("/dev/null"),
                  key="test-key", api=OrderAPI(), remote_sha=local_head,
                  check_worktree=False, ssh_probe=never, ssh_attempts=2, ssh_pause=0)
    except SystemExit as exc:
        text = str(exc)
        if "42" not in text or "never accepted SSH" not in text or "not creating another" not in text:
            raise SystemExit(f"vast self-test: a dead sshd said {exc}")
    else:
        raise SystemExit("vast self-test: a host that never accepted SSH was returned")
    if order.count("create") != 1 or "destroy" not in order:
        raise SystemExit(f"vast self-test: a failed probe re-rented or skipped destroy ({order})")

    class Refused:
        def run_raw(self, cmd):
            return 255, "", "ssh: connect to host ssh9.vast.ai port 15850: Connection refused\n"

    class Unsuitable:
        def run_raw(self, cmd):
            if cmd == "nvidia-smi":
                return 127, "", "bash: nvidia-smi: command not found\n"
            return 0, "", ""

    try:
        verify_box(Refused())
    except SystemExit as exc:
        if "not reachable" not in str(exc) or "not suitable" in str(exc):
            raise SystemExit(f"vast self-test: unreachable said {exc}")
    else:
        raise SystemExit("vast self-test: a refused connection was accepted")
    try:
        verify_box(Unsuitable())
    except SystemExit as exc:
        if "not suitable" not in str(exc) or "not reachable" in str(exc):
            raise SystemExit(f"vast self-test: unsuitable said {exc}")
    else:
        raise SystemExit("vast self-test: a missing nvidia-smi was accepted")

    order.clear()
    account_keys.clear()
    smoke_dir = Path(tempfile.mkdtemp(prefix="oice-smoke-"))
    smoke_key = smoke_dir / "vast_ed25519"

    class SmokeHost:
        def run_raw(self, cmd):
            if "nvidia-smi" in cmd:
                return 0, "NVIDIA GeForce RTX 3090\n", ""
            if "nvcc" in cmd:
                return 0, "Cuda compilation tools, release 12.8, V12.8.93\n", ""
            return 0, "", ""

    printed = io.StringIO()
    old_out = sys.stdout
    sys.stdout = printed
    try:
        smoke(hours=1, key="test-key", api=OrderAPI(), identity=smoke_key,
              host_factory=lambda *_args: SmokeHost(),
              ssh_probe=lambda _argv: True, ssh_pause=0)
    finally:
        sys.stdout = old_out
        for item in smoke_dir.iterdir():
            item.unlink()
        smoke_dir.rmdir()
    text = printed.getvalue()
    if "RTX 3090" not in text or "release 12.8" not in text:
        raise SystemExit(f"vast self-test: smoke printed {text!r}")
    if order.count("create") != 1 or "destroy" not in order:
        raise SystemExit(f"vast self-test: smoke order {order}")
    if any(item in ("sweep", "clone", "gate") for item in order):
        raise SystemExit(f"vast self-test: smoke did more than the box check ({order})")

    order.clear()
    account_keys.clear()

    class BuildHost(SmokeHost):
        def run(self, cmd):
            order.append(cmd)
            return 0, "", ""

    def fake_clone(_host, _token_file, pin):
        order.append("clone")
        if pin != local_head:
            raise SystemExit(f"vast self-test: smoke-build checked out {pin}")

    printed = io.StringIO()
    old_out = sys.stdout
    sys.stdout = printed
    try:
        smoke_build(live, hours=1, token_file=Path("/dev/null"), key="test-key",
                    api=OrderAPI(), identity=smoke_key,
                    host_factory=lambda *_args: BuildHost(),
                    ssh_probe=lambda _argv: True, ssh_pause=0,
                    clone=fake_clone, check_worktree=False, remote_sha=local_head,
                    prove_capture=False)
    finally:
        sys.stdout = old_out
    built = printed.getvalue()
    if "trainer compiled" not in built:
        raise SystemExit(f"vast self-test: smoke-build printed {built!r}")
    if order.count("create") != 1 or "destroy" not in order or "clone" not in order:
        raise SystemExit(f"vast self-test: smoke-build order {order}")
    if "make gate" not in order or "cd third_party/PufferLib && ./build.sh fice" not in order:
        raise SystemExit(f"vast self-test: smoke-build did not compile ({order})")
    if sweep.FLOAT_BUILD not in order:
        raise SystemExit(f"vast self-test: smoke-build did not build the float trainer ({order})")
    if order.index(sweep.FLOAT_BUILD) < order.index("cd third_party/PufferLib && ./build.sh fice"):
        raise SystemExit("vast self-test: the float build replaced the training build")
    if any(item == "sweep" for item in order):
        raise SystemExit(f"vast self-test: smoke-build ran an arm ({order})")
    for item in smoke_dir.iterdir():
        item.unlink()
    smoke_dir.rmdir()
    live.unlink(missing_ok=True)

    order.clear()

    class GoodAPI(OrderAPI):
        pass

    def ok_sweep(path, host=None):
        order.append("sweep")

    def ok_verify(ids):
        order.append("verify")
        if ids != ["arm"]:
            raise SystemExit(f"vast self-test: verified {ids}")

    # _collected reads the sweep's jsonl. Point provision at a temp index by
    # using a sweep whose stem we control: write sweeps/f7-17c-test.jsonl after
    # the call reads the stem. The test sweep file must exist for Path.stem.
    test_sweep = ROOT / "sweeps" / "f7-17c-test.json"
    test_index = ROOT / "sweeps" / "f7-17c-test.jsonl"
    test_sweep.write_text("{}\n", encoding="utf-8")
    test_index.write_text(json.dumps({"run_id": "arm", "status": "collected"}) + "\n", encoding="utf-8")
    try:
        # Skip the real clone by replacing _clone's caller path: provision always
        # calls verify_box and _clone. Those hit FakeHost and then the token file.
        # Drive the ordering function directly instead.
        _ordered(GoodAPI(), test_sweep, ok_sweep, ok_verify, order)
    finally:
        test_sweep.unlink(missing_ok=True)
        test_index.unlink(missing_ok=True)
    if order != ["create", "sweep", "verify", "destroy"]:
        raise SystemExit(f"vast self-test: order was {order}")

    secret = "planted-credential-value"
    loose_dir = Path(tempfile.mkdtemp(prefix="oice-env-"))
    loose = loose_dir / "creds.env"
    loose.write_text(f"VAST_API_KEY={secret}\n", encoding="utf-8")
    os.chmod(loose, 0o644)
    saved_key = os.environ.pop("VAST_API_KEY", None)
    try:
        try:
            load_dotenv(loose)
        except SystemExit as exc:
            text = str(exc)
            if "group- or world-readable" not in text:
                raise SystemExit(f"vast self-test: loose credential said {exc}")
            if secret in text:
                raise SystemExit("vast self-test: a credential was echoed")
        else:
            raise SystemExit("vast self-test: a world-readable credential file was accepted")
        if os.environ.get("VAST_API_KEY") == secret:
            raise SystemExit("vast self-test: a refused credential file was loaded")
        tight = loose_dir / "tight.env"
        tight.write_text("VAST_API_KEY=probe-value\n", encoding="utf-8")
        os.chmod(tight, 0o600)
        os.environ.pop("VAST_API_KEY", None)
        load_dotenv(tight)
        if os.environ.get("VAST_API_KEY") != "probe-value":
            raise SystemExit("vast self-test: a mode-600 credential file did not load")
        try:
            materialize_token(loose_dir / "missing-token", "")
        except SystemExit as exc:
            if "no such token file" not in str(exc):
                raise SystemExit(f"vast self-test: missing token file said {exc}")
        else:
            raise SystemExit("vast self-test: a missing token file was accepted")
    finally:
        os.environ.pop("VAST_API_KEY", None)
        if saved_key is not None:
            os.environ["VAST_API_KEY"] = saved_key
        loose.unlink(missing_ok=True)
        (loose_dir / "tight.env").unlink(missing_ok=True)

    ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT)
    if ignored.returncode != 0:
        raise SystemExit("vast self-test: .env is not ignored")
    history = subprocess.run(
        ["git", "log", "--all", "--oneline", "--", ".env"],
        cwd=ROOT, capture_output=True, text=True)
    if history.stdout.strip():
        raise SystemExit("vast self-test: .env appears in git history")

    secret_path = "/tmp/oice-sweep-private-key"
    ssh_host = SshHost("root", "box", 22, "/root/oice", secret_path)
    calls = []

    def capture(argv, **kwargs):
        calls.append(list(argv))

        class Done:
            returncode = 0
            stdout = ""
            stderr = ""

        return Done()

    real_run = subprocess.run
    subprocess.run = capture
    try:
        ssh_host.run("make gate")
        ssh_host.run_raw("echo hi")
        ssh_host.put("/tmp/local", "/tmp/remote")
        ssh_host.get("/tmp/remote", "/tmp/local")
    finally:
        subprocess.run = real_run
    if len(calls) != 4:
        raise SystemExit(f"vast self-test: expected 4 ssh/scp calls, got {calls}")
    for argv in calls:
        if "-i" not in argv or "IdentitiesOnly=yes" not in argv:
            raise SystemExit(f"vast self-test: identity flags missing from {argv}")
        slot = argv.index("-i") + 1
        for index, arg in enumerate(argv):
            if secret_path in arg and index != slot:
                raise SystemExit(
                    f"vast self-test: private key path leaked into a command: {argv}")
        if argv[0] == "ssh" and secret_path in argv[-1]:
            raise SystemExit(
                f"vast self-test: private key path is inside the remote command: {argv}")
    seen = {}
    real_capture = sweep.capture_agreement

    def fake_capture(_host, run_id, checkpoint):
        seen["run_id"] = run_id
        seen["checkpoint"] = checkpoint
        return "/root/oice/eval/runs/f7-shakedown-capture/gpu_actions.jsonl"

    class ShakedownHost:
        remote_root = "/root/oice"

        def run(self, cmd):
            if cmd.startswith("ls "):
                return 0, "eval/runs/f7-shakedown/checkpoints/0000000099614720.bin\n", ""
            if cmd.startswith("cat "):
                row = json.dumps({"reset": 0, "action": 3, "obs": [1.0], "mask": [1, 1]})
                return 0, row + "\n", ""
            return 0, "", ""

    sweep.capture_agreement = fake_capture
    printed = io.StringIO()
    old_out = sys.stdout
    sys.stdout = printed
    try:
        prove_shakedown_capture(ShakedownHost())
    finally:
        sys.stdout = old_out
        sweep.capture_agreement = real_capture
    if seen.get("checkpoint") != (
            "/root/oice/eval/runs/f7-shakedown/checkpoints/0000000099614720.bin"):
        raise SystemExit(
            f"vast self-test: shakedown capture used {seen.get('checkpoint')!r}")
    if "agree.py schema, n=1" not in printed.getvalue():
        raise SystemExit(f"vast self-test: schema line was {printed.getvalue()!r}")

    class DualHost:
        remote_root = "/root/oice"

        def run(self, cmd):
            if cmd.startswith("ls "):
                return 0, (
                    "eval/runs/s3-obsv3-d8-s73/checkpoints/0000000049807360.bin\n"
                    "eval/runs/s3-obsv3-d8-s73/checkpoints/0000000099614720.bin\n"), ""
            if cmd.startswith("cat "):
                row = json.dumps({"reset": 0, "action": 0, "obs": [1.0], "mask": [1, 1]})
                return 0, row + "\n", ""
            return 0, "", ""

        def get(self, remote, local):
            Path(local).write_bytes(b"x")

    dual_calls = []

    def dual_capture(_host, run_id, checkpoint, base_commit="", *,
                     binary="./puffer", filename="gpu_actions.jsonl"):
        dual_calls.append((binary, filename, checkpoint))
        return f"/root/oice/eval/runs/{run_id}/{filename}"

    def fake_check(actions, checkpoint):
        print("CPU/GPU agreement 1.0000 n=1")

    def fake_record(actions, checkpoint):
        print("CPU/GPU agreement (bf16, not gated) 0.9700 n=1")

    sweep.capture_agreement = dual_capture
    saved_check, saved_record = agree.check, agree.record_bf16
    agree.check = fake_check
    agree.record_bf16 = fake_record
    printed = io.StringIO()
    old_out = sys.stdout
    sys.stdout = printed
    try:
        prove_dual_capture(DualHost())
    finally:
        sys.stdout = old_out
        sweep.capture_agreement = real_capture
        agree.check = saved_check
        agree.record_bf16 = saved_record
    if [item[0] for item in dual_calls] != ["./puffer_float", "./puffer"]:
        raise SystemExit(f"vast self-test: dual capture binaries were {dual_calls!r}")
    if [item[1] for item in dual_calls] != ["gpu_actions.jsonl", "gpu_actions_bf16.jsonl"]:
        raise SystemExit(f"vast self-test: dual capture files were {dual_calls!r}")
    want_ckpt = "/root/oice/eval/runs/s3-obsv3-d8-s73/checkpoints/0000000099614720.bin"
    if not dual_calls or dual_calls[0][2] != want_ckpt:
        raise SystemExit(f"vast self-test: dual capture checkpoint was {dual_calls!r}")
    dual_text = printed.getvalue()
    if "agree.py schema, n=1" not in dual_text:
        raise SystemExit(f"vast self-test: dual capture schema line was {dual_text!r}")
    if ("CPU/GPU agreement 1.0000 n=1" not in dual_text
            or "CPU/GPU agreement (bf16, not gated) 0.9700 n=1" not in dual_text):
        raise SystemExit(f"vast self-test: dual capture lines were {dual_text!r}")
    prove_trainer_detaches()
    printed = io.StringIO()
    old_out = sys.stdout
    sys.stdout = printed
    try:
        ladder_dry_run("f7-11-d8")
        fast_plan = io.StringIO()
        sys.stdout = fast_plan
        ladder_dry_run("f7-11-d8", fast=True)
    finally:
        sys.stdout = old_out
    plan = [line for line in printed.getvalue().splitlines() if line.strip()]
    if "ladder rungs 8, 9 of its latest checkpoint" not in fast_plan.getvalue():
        raise SystemExit(f"vast self-test: fast ladder plan was {fast_plan.getvalue()!r}")
    if "ladder rungs 8, 9" in printed.getvalue():
        raise SystemExit("vast self-test: a full ladder dry-run said rungs 8, 9")
    if not plan or not plan[-1].endswith("destroy"):
        raise SystemExit(f"vast self-test: ladder dry-run plan was {plan!r}")
    if "nothing billed" not in plan[0] or "f7-11-d8" not in plan[0]:
        raise SystemExit(f"vast self-test: ladder dry-run header was {plan[0]!r}")
    both = io.StringIO()
    sys.stdout = both
    try:
        eval_dry_run("f7-11-d8", ["f7-11-d8"], "v1", fast=True)
    finally:
        sys.stdout = old_out
    both_text = both.getvalue()
    if ("nothing billed" not in both_text or "panels f7-11-d8" not in both_text
            or "panel.py" not in both_text or "ladder rungs 8, 9" not in both_text):
        raise SystemExit(f"vast self-test: combined dry-run header was {both_text!r}")
    if both_text.find("panel.py") > both_text.find("ladder rungs 8, 9"):
        raise SystemExit(f"vast self-test: panels did not precede ladders\n{both_text}")
    if default_eval_hours(True, True) != 5 or default_eval_hours(True, False) != 2:
        raise SystemExit("vast self-test: a combined rental's default hours changed")
    stage_a = panel_tool.label_stage("panel", "f7-11-d8~argmax")
    stage_b = panel_tool.label_stage("panel", "f7-11-d8~t0.5")
    if stage_a == stage_b:
        raise SystemExit(f"vast self-test: two labels of one run shared {stage_a}")
    try:
        ladder_dry_run("f7-11-d8@1")
    except SystemExit as exc:
        if "step 1" not in str(exc):
            raise SystemExit(f"vast self-test: a missing step said {exc}")
    else:
        raise SystemExit("vast self-test: a missing step was planned")
    try:
        ladder_dry_run("f7-46-missing")
    except SystemExit as exc:
        if "origin/run/f7-46-missing" not in str(exc):
            raise SystemExit(f"vast self-test: a missing run said {exc}")
    else:
        raise SystemExit("vast self-test: a missing run branch was planned")
    printed = io.StringIO()
    sys.stdout = printed
    try:
        ladder_dry_run(["f7-11-d8", "f7-11-d8"])
    finally:
        sys.stdout = old_out
    plan = [line for line in printed.getvalue().splitlines() if line.strip()]
    fetches = [line for line in plan if "fetch origin/run/f7-11-d8" in line]
    if len(fetches) != 2 or not plan[-1].endswith("destroy") or "f7-11-d8, f7-11-d8" not in plan[0]:
        raise SystemExit(f"vast self-test: a two-run ladder plan was {plan!r}")

    class LadderHost:
        """The box, as the ladder-only job sees it. Every command is kept."""
        remote_root = "/root/oice"

        def __init__(self, sidecar: bool = True):
            self.cmds: list[str] = []
            self.sidecar = sidecar

        def run(self, cmd: str):
            self.cmds.append(cmd)
            if cmd.startswith("git ls-tree"):
                return 0, (
                    "eval/runs/f7-11-d8/checkpoints/0000000099614720.bin\n"
                    "eval/runs/f7-11-d8/checkpoints/0000000099614720.json\n"), ""
            if cmd.startswith("test -f"):
                return (0 if self.sidecar else 1), "", ""
            if "eval.py" in cmd and "--arm" in cmd:
                raise SystemExit(f"vast self-test: the ladder ran synchronously ({cmd})")
            if "ladder.rc" in cmd and "grep -c seat" in cmd:
                return 0, "0\n20\n", ""
            return 0, "", ""

        def start_trainer(self, command: str, console: str, sentinel: str) -> int:
            self.cmds.append(command)
            return 555

        def signal_group(self, pid: int, sig: int) -> None:
            return None

    saved_poll = sweep.LADDER_POLL_S
    sweep.LADDER_POLL_S = 0
    staged = LadderHost()
    try:
        _ladder_on_box(staged, "f7-11-d8", time.time() + 3600)
    finally:
        sweep.LADDER_POLL_S = saved_poll
    archive = [cmd for cmd in staged.cmds if "git archive" in cmd]
    if len(archive) != 1 or "eval/runs/f7-11-d8/checkpoints" not in archive[0] \
            or "tar -x" not in archive[0]:
        raise SystemExit(f"vast self-test: the checkpoints directory was not staged ({staged.cmds})")
    if any("cat-file" in cmd for cmd in staged.cmds):
        raise SystemExit("vast self-test: the ladder job copied one file instead of the directory")
    ladder_cmd = next((cmd for cmd in staged.cmds if "eval.py" in cmd and "--arm" in cmd), "")
    want = (
        "--weights-local "
        + panel_tool.label_stage("ladder", "f7-11-d8")
        + "/eval/runs/f7-11-d8/checkpoints/0000000099614720.bin")
    if want not in ladder_cmd:
        raise SystemExit(f"vast self-test: the ladder was handed {ladder_cmd!r}")
    if not ladder_cmd.startswith("cd /root/oice && python3 -u tools/eval.py"):
        raise SystemExit(f"vast self-test: the ladder was not detached from the repo root ({ladder_cmd!r})")
    checked = next((cmd for cmd in staged.cmds if cmd.startswith("test -f")), "")
    if "0000000099614720.json" not in checked:
        raise SystemExit(f"vast self-test: the sidecar was not checked ({checked!r})")
    if staged.cmds.index(checked) > staged.cmds.index(ladder_cmd):
        raise SystemExit("vast self-test: the sidecar was checked after the ladder ran")
    without = LadderHost(sidecar=False)
    try:
        _ladder_on_box(without, "f7-11-d8")
    except SystemExit as exc:
        if "sidecar" not in str(exc) or "0000000099614720.json" not in str(exc):
            raise SystemExit(f"vast self-test: a missing sidecar said {exc}")
    else:
        raise SystemExit("vast self-test: a checkpoint without its sidecar was laddered")
    if any("eval.py" in cmd for cmd in without.cmds):
        raise SystemExit("vast self-test: the ladder ran without the sidecar")

    class PanelHost:
        """Two candidates. Each panel.py gets its own stage directory."""
        remote_root = "/root/oice"

        def __init__(self):
            self.cmds: list[str] = []

        def run(self, cmd: str):
            self.cmds.append(cmd)
            if cmd.strip() == "nproc":
                return 0, "104\n", ""
            if "panel-reports" in cmd and "git ls-tree" in cmd:
                return 0, "6\n", ""
            if "git ls-tree" in cmd and "checkpoints" in cmd:
                match = re.search(r"eval/runs/([^/\s]+)/checkpoints", cmd)
                rid = match.group(1) if match else "missing"
                return 0, f"eval/runs/{rid}/checkpoints/0000000099614720.bin\n", ""
            if "progress.log" in cmd:
                return 0, "0\ndone 90/90 toy seat 0 seed 1 1.0s\n", ""
            return 0, "", ""

        def start_trainer(self, command: str, console: str, sentinel: str) -> int:
            self.cmds.append(command)
            return 4242

        def signal_group(self, pid: int, sig: int) -> None:
            return None

        @property
        def vcpu(self) -> int:
            _, out, _ = self.run("nproc")
            return int(out.strip() or "0")

    saved_panel_poll = sweep.LADDER_POLL_S
    sweep.LADDER_POLL_S = 0
    panel_host = PanelHost()
    try:
        _panels_on_box(panel_host, ["pane-a", "pane-b"], "v2", time.time() + 3600)
    finally:
        sweep.LADDER_POLL_S = saved_panel_poll
    starts = [cmd for cmd in panel_host.cmds if "tools/panel.py" in cmd]
    follows = [i for i, cmd in enumerate(panel_host.cmds) if "panel-followup" in cmd]
    start_at = [i for i, cmd in enumerate(panel_host.cmds) if "tools/panel.py" in cmd]
    if len(starts) != 2 or len(follows) != 2 or max(start_at) > min(follows):
        raise SystemExit(
            f"vast self-test: the two panels were not started before follow-up ({panel_host.cmds})")
    if "/tmp/oice-panel-pane-a" not in starts[0] or "/tmp/oice-panel-pane-b" not in starts[1]:
        raise SystemExit(f"vast self-test: panel stages were {starts}")
    if "--jobs 52" not in starts[0] or "--jobs 52" not in starts[1]:
        raise SystemExit(f"vast self-test: jobs were not cores/candidates ({starts})")
    if not all(cmd.startswith("cd /root/oice && python3 -u tools/panel.py") for cmd in starts):
        raise SystemExit(f"vast self-test: panel.py was not detached ({starts})")
    if "pane-a" not in panel_host.cmds[follows[0]] or "pane-b" not in panel_host.cmds[follows[1]]:
        raise SystemExit(f"vast self-test: follow-ups were {follows}")

    # A console tail that starts inside a UTF-8 character must come back
    # as text, not raise. The transport is bash here; the decode is the
    # same code path an ssh reply takes.
    torn = SshHost("u", "h", 22, "", "/dev/null")
    torn._ssh = ["bash", "-c"]
    rc, out, _err = torn.run("printf '\\x80\\x94\\x82 entropy_in_range 3.51 \\xe2\\x94\\x82'")
    if rc != 0 or "entropy_in_range 3.51" not in out:
        raise SystemExit(f"vast self-test: a torn console tail said rc {rc} {out!r}")
    rc, out, _err = torn.run_raw("printf '\\x80abc'")
    if rc != 0 or "abc" not in out:
        raise SystemExit(f"vast self-test: run_raw on a torn tail said rc {rc} {out!r}")
    try:
        _terminated(signal.SIGTERM, None)
    except SystemExit as exc:
        if exc.code != 128 + int(signal.SIGTERM):
            raise SystemExit(f"vast self-test: SIGTERM exited with {exc.code}")
    else:
        raise SystemExit("vast self-test: SIGTERM did not raise")
    class _Status:
        def __init__(self, returncode: int):
            self.returncode = returncode

    try:
        real_preflight(lambda cmd, cwd=None: _Status(2))
    except SystemExit as exc:
        if "nothing was created" not in str(exc):
            raise SystemExit(f"vast self-test: a failed preflight said {exc}") from exc
    else:
        raise SystemExit("vast self-test: a failed preflight was accepted")

    def refuse_preflight(run=None):
        raise SystemExit("vast: local self-tests failed; nothing was created")

    local_self_tests = refuse_preflight
    order.clear()
    preflight_sweep = ROOT / "sweeps" / "f7-93q-preflight.json"
    preflight_sweep.write_text(
        json.dumps({"base_commit": local_head, "arms": []}) + "\n", encoding="utf-8")
    preflight_key = Path(tempfile.mkdtemp(prefix="oice-pre-")) / "vast_ed25519"
    try:
        ensure_local_keypair(preflight_key)
        preflight_pub = Path(str(preflight_key) + ".pub").read_text(encoding="utf-8").strip()
        account_keys.append({"id": 13, "public_key": preflight_pub, "key": preflight_pub})
        try:
            provision(preflight_sweep, hours=1, token_file=Path("/dev/null"),
                      key="test-key", api=OrderAPI(), identity=preflight_key,
                      remote_sha=local_head, check_worktree=False)
        except SystemExit as exc:
            if "nothing was created" not in str(exc):
                raise SystemExit(f"vast self-test: preflight refusal said {exc}") from exc
        else:
            raise SystemExit("vast self-test: a failed preflight provisioned")
        if "create" in order:
            raise SystemExit(f"vast self-test: a failed preflight created an instance ({order})")
    finally:
        preflight_sweep.unlink(missing_ok=True)
        parent = preflight_key.parent
        for path in parent.glob("*"):
            path.unlink()
        parent.rmdir()
        account_keys[:] = [row for row in account_keys if int(row["id"]) != 13]
    local_self_tests = lambda run=None: None
    order.clear()

    # The process status, not the message. A string SystemExit is status 1.
    status = subprocess.run(
        [sys.executable, "-c",
         "import sys\n"
         "sys.path.insert(0, 'tools')\n"
         "import vast\n"
         "try:\n"
         "    raise SystemExit('vast: make gate failed on the box')\n"
         "except SystemExit as exc:\n"
         "    vast._exit_nonzero(exc)\n"],
        cwd=ROOT, capture_output=True, text=True)
    if status.returncode == 0 or "make gate failed" not in (status.stderr or ""):
        raise SystemExit(
            f"vast self-test: a failed gate exited {status.returncode}: {status.stderr!r}")
    sweep_status = subprocess.run(
        [sys.executable, "-c",
         "import sys\n"
         "sys.path.insert(0, 'tools')\n"
         "import vast\n"
         "try:\n"
         "    raise SystemExit('sweep blew up')\n"
         "except SystemExit as exc:\n"
         "    vast._exit_nonzero(exc)\n"],
        cwd=ROOT, capture_output=True, text=True)
    if sweep_status.returncode == 0 or "blew up" not in (sweep_status.stderr or ""):
        raise SystemExit(
            f"vast self-test: a failed sweep exited {sweep_status.returncode}")

    # SIGTERM after a create, at each stage, destroys every instance.
    # s30a75 died during SSH wait and left its instance up.
    previous_term = signal.getsignal(signal.SIGTERM)
    install_term_handler()
    global _clone
    saved_clone = _clone

    def quiet_clone(host, token_file, pin=""):
        return None

    try:
        _clone = quiet_clone
        sig_sweep = ROOT / "sweeps" / "f7-93q-signal.json"
        sig_sweep.write_text(
            json.dumps({"base_commit": local_head, "arms": []}) + "\n", encoding="utf-8")
        sig_key = Path(tempfile.mkdtemp(prefix="oice-sig-")) / "vast_ed25519"
        try:
            ensure_local_keypair(sig_key)
            public_line = Path(str(sig_key) + ".pub").read_text(encoding="utf-8").strip()
            account_keys.append({"id": 11, "public_key": public_line, "key": public_line})

            class SignalAPI(OrderAPI):
                def __init__(self, ghost: bool = False):
                    self.ghost = ghost
                    self.rows = []
                    self.destroyed = []
                    self.offers_used = []

                def instances(self):
                    return list(self.rows)

                def search(self, min_cores=0):
                    return [
                        {"id": 11, "type": "ondemand", "cpu_cores_effective": 32,
                         "cuda_max_good": 12.8, "compute_cap": 8.6, "dph_total": 0.2},
                        {"id": 12, "type": "ondemand", "cpu_cores_effective": 32,
                         "cuda_max_good": 12.8, "compute_cap": 8.6, "dph_total": 0.3},
                    ]

                def create(self, offer_id, sweep_id, deadline, public=None):
                    self.offers_used.append(offer_id)
                    if self.ghost and offer_id == 11:
                        self.rows.append({"id": 57151387})
                        raise SystemExit("vast: PUT failed: 400 no_such_ask")
                    iid = 80 if offer_id == 12 else 42
                    self.rows.append({"id": iid})
                    return iid

                def destroy(self, instance_id):
                    self.destroyed.append(int(instance_id))

            def host_for(stage: str):
                armed = {"go": True}

                class Host:
                    remote_root = "/root/oice"

                    def run(self, cmd: str):
                        if armed["go"] and (
                                (stage == "gate" and cmd == "make gate")
                                or (stage == "build" and "build_env" in cmd)):
                            armed["go"] = False
                            os.kill(os.getpid(), signal.SIGTERM)
                        return 0, "", ""

                    def run_raw(self, cmd: str):
                        if armed["go"] and stage == "setup":
                            armed["go"] = False
                            os.kill(os.getpid(), signal.SIGTERM)
                        return 0, "", ""

                    def put(self, local: str, remote: str) -> None:
                        return None

                def factory(*_args):
                    return Host()

                return factory

            def probe_for(stage: str):
                def probe(_argv):
                    if stage == "ssh":
                        os.kill(os.getpid(), signal.SIGTERM)
                    return True
                return probe

            def sweep_for(stage: str):
                def runner(path, host=None, supersede=None):
                    if stage == "sweep":
                        os.kill(os.getpid(), signal.SIGTERM)
                return runner

            for stage in ("setup", "ssh", "build", "gate", "sweep"):
                api = SignalAPI()
                try:
                    provision(
                        sig_sweep, hours=1, token_file=Path("/dev/null"),
                        key="test-key", api=api, identity=sig_key,
                        remote_sha=local_head, check_worktree=False,
                        host_factory=host_for(stage), ssh_probe=probe_for(stage),
                        run_sweep=sweep_for(stage))
                except SystemExit as exc:
                    if exc.code != 128 + int(signal.SIGTERM):
                        raise SystemExit(
                            f"vast self-test: SIGTERM at {stage} said {exc}") from exc
                else:
                    raise SystemExit(f"vast self-test: SIGTERM at {stage} returned")
                if not api.destroyed or set(api.destroyed) != {42}:
                    raise SystemExit(
                        f"vast self-test: SIGTERM at {stage} destroyed {api.destroyed}")

            ghost = SignalAPI(ghost=True)
            try:
                provision(
                    sig_sweep, hours=1, token_file=Path("/dev/null"),
                    key="test-key", api=ghost, identity=sig_key,
                    remote_sha=local_head, check_worktree=False,
                    host_factory=host_for("gate"), ssh_probe=probe_for("gate"),
                    run_sweep=sweep_for("gate"))
            except SystemExit as exc:
                if exc.code != 128 + int(signal.SIGTERM):
                    raise SystemExit(f"vast self-test: a ghost retry said {exc}") from exc
            else:
                raise SystemExit("vast self-test: a ghost retry returned")
            if set(ghost.destroyed) != {57151387, 80}:
                raise SystemExit(
                    f"vast self-test: a ghost retry destroyed {ghost.destroyed}")
        finally:
            sig_sweep.unlink(missing_ok=True)
            parent = sig_key.parent
            for path in parent.glob("*"):
                path.unlink()
            parent.rmdir()
    finally:
        _clone = saved_clone
        signal.signal(signal.SIGTERM, previous_term)

    rebuild_engine_lib = real_rebuild
    local_self_tests = real_preflight
    print("VAST SELF-TEST ok: an expired instance is reaped; destroy follows the checksum; the trainer detaches")


def default_eval_hours(panel: bool, ladder: bool) -> int:
    """One rental that runs panels and ladders gets five hours. Either
    kind alone keeps the two-hour default."""
    if panel and ladder:
        return 5
    return 2


def origin_run_sha(run_id: str) -> str:
    """The tip of origin/run/<id>. A missing branch is a refusal, before
    anything is rented."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise SystemExit(f"vast: refusing run id {run_id!r}")
    local = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"origin/run/{run_id}^{{commit}}"],
        cwd=ROOT, capture_output=True, text=True)
    local_sha = local.stdout.strip()
    if local.returncode == 0 and len(local_sha) == 40:
        return local_sha
    remote = subprocess.run(
        ["git", "ls-remote", "--heads", "origin", f"run/{run_id}"],
        cwd=ROOT, capture_output=True, text=True)
    line = remote.stdout.strip().splitlines()
    if remote.returncode != 0 or not line:
        raise SystemExit(f"vast: origin/run/{run_id} does not exist")
    sha = line[0].split()[0]
    if len(sha) != 40:
        raise SystemExit(f"vast: origin/run/{run_id} does not exist")
    return sha


def ladder_step(run_id: str, fast: bool = False) -> str:
    parsed = panel_tool.parse_candidate(run_id)
    if parsed.suffix:
        dest = f"eval/runs/{parsed.run_id}/ladder/{parsed.suffix}/"
        if fast:
            return f"ladder rungs 8, 9 into {dest}"
        return f"ladder its checkpoint into {dest}"
    if fast:
        return "ladder rungs 8, 9 of its latest checkpoint"
    return f"ladder its latest checkpoint into eval/runs/{parsed.run_id}/ladder/"


def ladder_plan(run_id: str, fast: bool = False) -> list[str]:
    parsed = panel_tool.parse_candidate(run_id)
    return [
        "provision",
        "clone at the pin",
        "make gate",
        f"fetch origin/run/{parsed.run_id}",
        ladder_step(run_id, fast),
        "push the follow-up",
        "verify the sums here",
        "destroy",
    ]


def _run_ids(run_id) -> list[str]:
    """--ladder repeats: several runs on one rental, one after another."""
    ids = [run_id] if isinstance(run_id, str) else list(run_id)
    if not ids:
        raise SystemExit("vast: --ladder needs a run id")
    return ids


def ladder_dry_run(run_id, fast: bool = False) -> None:
    """Print the ladder-only plan. Creates nothing and does not bill."""
    ids = _run_ids(run_id)
    parsed = [panel_tool.parse_candidate(rid) for rid in ids]
    for item in parsed:
        origin_run_sha(item.run_id)
        panel_tool.require_checkpoint(item)
    steps = ["provision", "clone at the pin", "make gate"]
    for rid, item in zip(ids, parsed):
        steps += [
            f"fetch origin/run/{item.run_id}",
            ladder_step(rid, fast),
            "push the follow-up",
        ]
    steps += ["verify the sums here", "destroy"]
    print(f"vast ladder dry-run: {', '.join(ids)}; nothing billed")
    for index, step in enumerate(steps, 1):
        print(f"{index}. {step}")


def _panel_ids(spec: str) -> list[str]:
    """--panel is one comma-separated list, several runs on one rental."""
    ids = [part.strip() for part in spec.split(",") if part.strip()]
    if not ids:
        raise SystemExit("vast: --panel needs a run id")
    return ids


def panel_dry_run(spec: str, version: str) -> None:
    """Print the panel-only plan. Creates nothing and does not bill."""
    if not panel_tool.known_panel_version(version):
        raise SystemExit(f"vast: unknown panel version {version!r}")
    ids = _panel_ids(spec)
    parsed = [panel_tool.parse_candidate(rid) for rid in ids]
    for item in parsed:
        origin_run_sha(item.run_id)
        panel_tool.require_checkpoint(item)
    steps = ["provision", "clone at the pin", "make gate"]
    for item in parsed:
        directory = item.run_id if item.is_default else item.text
        steps += [
            f"fetch origin/run/{item.run_id}",
            f"panel.py into eval/panel-reports/{version}/{directory}/",
            "push the follow-up",
        ]
    steps += ["verify the sums here", "destroy"]
    print(f"vast panel dry-run: {', '.join(ids)}; nothing billed")
    for index, step in enumerate(steps, 1):
        print(f"{index}. {step}")


def eval_dry_run(panel_spec: str, ladders, version: str, fast: bool = False) -> None:
    """Panels first, then ladders, on one rental. Creates nothing."""
    if not panel_tool.known_panel_version(version):
        raise SystemExit(f"vast: unknown panel version {version!r}")
    panel_ids = _panel_ids(panel_spec)
    ladder_ids = _run_ids(ladders)
    panels = [panel_tool.parse_candidate(rid) for rid in panel_ids]
    rungs = [panel_tool.parse_candidate(rid) for rid in ladder_ids]
    for item in panels + rungs:
        origin_run_sha(item.run_id)
        panel_tool.require_checkpoint(item)
    steps = ["provision", "clone at the pin", "make gate"]
    for item in panels:
        directory = item.run_id if item.is_default else item.text
        steps += [
            f"fetch origin/run/{item.run_id}",
            f"panel.py into eval/panel-reports/{version}/{directory}/",
            "push the follow-up",
        ]
    for rid, item in zip(ladder_ids, rungs):
        steps += [
            f"fetch origin/run/{item.run_id}",
            ladder_step(rid, fast),
            "push the follow-up",
        ]
    steps += ["verify the sums here", "destroy"]
    print(
        f"vast eval dry-run: panels {', '.join(panel_ids)}; "
        f"ladders {', '.join(ladder_ids)}; nothing billed")
    for index, step in enumerate(steps, 1):
        print(f"{index}. {step}")


def _poll_panels(host, jobs: list[dict], deadline: float) -> dict[str, str]:
    """Poll every candidate's sentinel. They were started together."""
    poll_s = sweep.LADDER_POLL_S
    progress_s = sweep.LADDER_PROGRESS_S
    pending = list(jobs)
    results: dict[str, str] = {}
    started = time.time()
    reported = {job["run_id"]: started for job in jobs}
    last_count = {job["run_id"]: 0 for job in jobs}
    last_move = {job["run_id"]: started for job in jobs}
    slowest = {job["run_id"]: 0.0 for job in jobs}
    misses = 0
    while pending:
        ssh_failed = False
        ssh_err = ""
        still = []
        for job in pending:
            if job["run_id"] in results:
                continue
            probe = (
                f"if [ -f {shlex.quote(job['sentinel'])} ]; then "
                f"cat {shlex.quote(job['sentinel'])}; else echo none; fi; "
                f"{sweep.panel_progress_probe(job['out_dir'])}")
            try:
                rc, text, err = host.run(probe)
            except SystemExit as exc:
                rc, text, err = 255, "", str(exc)
            if rc != 0:
                ssh_failed = True
                ssh_err = err or text or str(rc)
                break
            lines = [line.strip() for line in text.splitlines()]
            status = lines[0] if lines else "none"
            count, total, seconds = sweep.parse_panel_progress(lines[1] if len(lines) > 1 else "")
            if status == "none":
                now = time.time()
                if count > last_count[job["run_id"]]:
                    last_count[job["run_id"]] = count
                    last_move[job["run_id"]] = now
                slowest[job["run_id"]] = max(slowest[job["run_id"]], seconds)
                stall = max(sweep.PANEL_STALL_MIN_S, 4.0 * slowest[job["run_id"]])
                if now >= deadline or now - last_move[job["run_id"]] >= stall:
                    why = ("past the deadline" if now >= deadline else "stalled")
                    print(f"panel {job['run_id']}: {why} at {count}/{total or '?'}; "
                          "diagnostic follows")
                    print(sweep.panel_stall_diagnostic(
                        host, job["pid"], job["console"], job["out_dir"]))
                    host.signal_group(job["pid"], signal.SIGKILL)
                    results[job["run_id"]] = sweep.ladder_detail(
                        f"panel {why} at {count}/{total or '?'}")
                else:
                    if now - reported[job["run_id"]] >= progress_s:
                        print(
                            f"panel {job['run_id']}: payloads {count}/{total or '?'} after "
                            f"{int(now - started)}s")
                        reported[job["run_id"]] = now
                    still.append(job)
            elif status == "0":
                print(
                    f"panel {job['run_id']}: payloads {count}/{total or '?'}, exit 0 after "
                    f"{int(time.time() - started)}s")
                results[job["run_id"]] = "ok"
            else:
                _rc, tail, _err = host.run(f"tail -n 30 {shlex.quote(job['console'])}")
                said = [line for line in tail.splitlines() if line.strip()]
                print(f"panel {job['run_id']}: exit {status}; its console ends:")
                for line in said:
                    print(f"  {line}")
                _rc, box, _err = host.run(
                    "free -m; df -h / /tmp; dmesg 2>/dev/null | tail -n 5 || true")
                for line in box.splitlines():
                    print(f"  box: {line}")
                results[job["run_id"]] = sweep.ladder_detail(
                    f"panel exit {status}: {said[-1]}" if said else f"panel exit {status}")
        if ssh_failed:
            misses += 1
            if misses >= sweep.LADDER_SSH_MISSES:
                for job in pending:
                    results.setdefault(
                        job["run_id"],
                        sweep.ladder_detail(f"the box stopped answering ({ssh_err})"))
                break
            time.sleep(poll_s)
            continue
        misses = 0
        pending = still
        if pending:
            time.sleep(poll_s)
    return results


def _panels_on_box(host, run_ids: list[str], version: str,
                   deadline: float | None = None) -> None:
    """Fetch the runs and panel them together. One panel.py per candidate,
    --jobs = cores / candidates, its own stage directory. The follow-up
    commit stays one per candidate, after every panel.py has finished."""
    if not panel_tool.known_panel_version(version):
        raise SystemExit(f"vast: unknown panel version {version!r}")
    if not run_ids:
        raise SystemExit("vast: --panel needs a run id")
    if deadline is None:
        deadline = time.time() + sweep.DEFAULT_WALL_S
    cores = int(host.vcpu)
    jobs_each = max(1, cores // len(run_ids))
    started = []
    for rid in run_ids:
        parsed = panel_tool.parse_candidate(rid)
        rc, out, err = host.run(f"git fetch origin {shlex.quote('run/' + parsed.run_id)}")
        if rc != 0:
            raise SystemExit(f"vast: fetch origin/run/{parsed.run_id} failed:\n{err or out}")
        started.append(sweep.panel_start(
            host, rid, version, jobs=jobs_each,
            stage=panel_tool.label_stage("panel", parsed.text),
            ref=f"origin/run/{parsed.run_id}"))
    results = _poll_panels(host, started, deadline)
    errors = []
    for job in started:
        status = results.get(job["run_id"])
        if status != "ok":
            errors.append(f"{job['run_id']}: {status}")
            continue
        committed = sweep.panel_commit(host, job["run_id"], version, job["out_dir"])
        if not str(committed).startswith("adopted"):
            errors.append(f"{job['run_id']}: {committed}")
    if errors:
        raise SystemExit("vast: panel " + "; ".join(errors))


def _ladder_on_box(host, run_id: str, deadline: float | None = None,
                   fast: bool = False) -> None:
    """Fetch the run, ladder its latest checkpoint, push the follow-up.
    No training. The binary is the one eval.py builds for this run. The
    ladder runs detached and is polled until its sentinel, so a dropped
    SSH session cannot take the ladder with it."""
    if deadline is None:
        deadline = time.time() + sweep.DEFAULT_WALL_S
    parsed = panel_tool.parse_candidate(run_id)
    rc, out, err = host.run(f"git fetch origin {shlex.quote('run/' + parsed.run_id)}")
    if rc != 0:
        raise SystemExit(f"vast: fetch origin/run/{parsed.run_id} failed:\n{err or out}")
    # The whole checkpoints directory, staged out of the branch, sidecar
    # checked: sweep.stage_checkpoints, shared with the sweep's own
    # ladder step. The basename is what the cell records.
    stage = panel_tool.label_stage("ladder", parsed.text)
    try:
        staged = sweep.stage_checkpoints(
            host, parsed.run_id, f"origin/run/{parsed.run_id}", stage=stage)
        dest = sweep.staged_checkpoint(staged, run_id)
    except SystemExit as exc:
        raise SystemExit(f"vast: {exc}") from None
    out_dir = f"eval/runs/{parsed.run_id}/ladder"
    if parsed.suffix:
        out_dir += f"/{parsed.suffix}"
    remote_out = f"{host.remote_root.rstrip('/')}/{out_dir}"
    progress = f"ls {shlex.quote(remote_out)} 2>/dev/null | grep -c seat || true"
    status = sweep.run_ladder_detached(
        host, parsed.run_id, sweep.ladder_eval_command(
            run_id, dest, out_dir, sweep.FAST_LADDER_BOTS if fast else None),
        deadline, stage=stage, progress=progress)
    if status != "ok":
        raise SystemExit(f"vast: ladder {status}")
    rc, out, err = host.run(" ".join([
        "python3", "tools/box_collect.py",
        "--ladder-followup",
        "--run-id", shlex.quote(parsed.run_id),
        "--ladder", shlex.quote(out_dir),
    ]))
    if rc != 0:
        raise SystemExit(f"vast: ladder follow-up failed:\n{err or out}")


def provision_ladder(run_id, *, hours: float, token_file: Path, key: str,
                     api: VastAPI | None = None, host_factory=None,
                     identity: Path | None = None, ssh_probe=None,
                     ssh_attempts: int = 60, ssh_pause: float = 10,
                     clone=None, verify=None, min_cores: int = MIN_CORES_SMOKE,
                     fast: bool = False) -> None:
    """Rent, ladder one existing run, verify the sums here, destroy.
    The pin is origin/main: that is the ladder program, not the commit
    the arm was trained at. No training."""
    run_ids = _run_ids(run_id)
    verify_ids: list[str] = []
    for rid in run_ids:
        parsed = panel_tool.parse_candidate(rid)
        origin_run_sha(parsed.run_id)
        panel_tool.require_checkpoint(parsed)
        if parsed.run_id not in verify_ids:
            verify_ids.append(parsed.run_id)
    label = panel_tool.parse_candidate(run_ids[0]).run_id if len(run_ids) == 1 else "ladder"
    if hours <= 0 or hours > MAX_HOURS:
        raise SystemExit(f"vast: hours must be in (0, {MAX_HOURS}]")
    api = api or VastAPI(key)
    private, public, fingerprint = ensure_local_keypair(identity)
    key_id = None
    created_key = False
    try:
        key_id, created_key = attach_or_refuse(api, public, fingerprint)
        if len(api.instances()) >= MAX_INSTANCES:
            raise SystemExit(f"vast: instance cap is {MAX_INSTANCES}")
        offer = choose_offer(offers_with(api, min_cores), min_cores)
        print(
            f"vast: {offer.get('gpu_name')}, {float(offer.get('cpu_cores_effective') or 0):.0f} "
            f"effective cores, ${float(offer.get('dph_total') or 0):.3f}/h")
        deadline = int(time.time() + hours * 3600)
        instance_id = api.create(int(offer["id"]), label, deadline, public=public)
        host = None
        stage = "setup"
        error = None
        try:
            host = _wait_host(
                api, instance_id, host_factory or SshHost, identity=str(private),
                attempts=ssh_attempts, pause=ssh_pause, probe=ssh_probe)
            host.instance_id = str(instance_id)
            verify_box(host)
            pin = origin_main_sha()
            (clone or _clone)(host, token_file, pin)
            rc, out, err = host.run("make gate")
            if rc != 0:
                raise SystemExit(f"vast: make gate failed on the box:\n{err or out}")
            for rid in run_ids:
                _ladder_on_box(host, rid, deadline, fast=fast)
            stage = "verify"
            checker = verify or (
                lambda: verify_here(verify_ids, instance_id=instance_id, deadline=deadline,
                                    agreement=False))
            checker()
            stage = "done"
        except BaseException as exc:
            error = exc
        finally:
            if host is not None:
                try:
                    clear_push_credential(host)
                except Exception:
                    pass
            if stage != "verify":
                try:
                    api.destroy(instance_id)
                except BaseException as exc:
                    print(
                        f"vast: instance {instance_id} was not destroyed: {exc}. "
                        "python3 tools/vast.py --reap",
                        file=sys.stderr)
                    if error is None:
                        error = exc
        if error is not None:
            raise error
    finally:
        if created_key:
            release_ssh_key(api, key_id, fingerprint)


def provision_panel(spec: str, version: str, *, hours: float, token_file: Path, key: str,
                    api: VastAPI | None = None, host_factory=None,
                    identity: Path | None = None, ssh_probe=None,
                    ssh_attempts: int = 60, ssh_pause: float = 10,
                    clone=None, verify=None, min_cores: int = MIN_CORES_LADDER,
                    ladders=None, fast: bool = False) -> None:
    """Rent, panel existing runs, verify the sums here, destroy.
    The pin is origin/main. No training. Same fastest-box rule as the ladder.
    ladders, when set, run after every panel on the same rental. --hours
    is that rental's budget for the sum of the jobs. The label is eval
    when there is more than one job."""
    if not panel_tool.known_panel_version(version):
        raise SystemExit(f"vast: unknown panel version {version!r}")
    run_ids = _panel_ids(spec)
    ladder_ids = _run_ids(ladders) if ladders else []
    for rid in run_ids + ladder_ids:
        parsed = panel_tool.parse_candidate(rid)
        origin_run_sha(parsed.run_id)
        panel_tool.require_checkpoint(parsed)
    if ladder_ids and len(run_ids) + len(ladder_ids) > 1:
        label = "eval"
    elif len(run_ids) == 1:
        label = panel_tool.parse_candidate(run_ids[0]).run_id
    else:
        label = "panel"
    verify_ids: list[str] = []
    for rid in run_ids + ladder_ids:
        real = panel_tool.parse_candidate(rid).run_id
        if real not in verify_ids:
            verify_ids.append(real)
    if hours <= 0 or hours > MAX_HOURS:
        raise SystemExit(f"vast: hours must be in (0, {MAX_HOURS}]")
    api = api or VastAPI(key)
    private, public, fingerprint = ensure_local_keypair(identity)
    key_id = None
    created_key = False
    try:
        key_id, created_key = attach_or_refuse(api, public, fingerprint)
        if len(api.instances()) >= MAX_INSTANCES:
            raise SystemExit(f"vast: instance cap is {MAX_INSTANCES}")
        offer = choose_offer(offers_with(api, min_cores), min_cores)
        print(
            f"vast: {offer.get('gpu_name')}, {float(offer.get('cpu_cores_effective') or 0):.0f} "
            f"effective cores, ${float(offer.get('dph_total') or 0):.3f}/h")
        deadline = int(time.time() + hours * 3600)
        instance_id = api.create(int(offer["id"]), label, deadline, public=public)
        host = None
        stage = "setup"
        error = None
        try:
            host = _wait_host(
                api, instance_id, host_factory or SshHost, identity=str(private),
                attempts=ssh_attempts, pause=ssh_pause, probe=ssh_probe)
            host.instance_id = str(instance_id)
            verify_box(host)
            pin = origin_main_sha()
            (clone or _clone)(host, token_file, pin)
            rc, out, err = host.run("make gate")
            if rc != 0:
                raise SystemExit(f"vast: make gate failed on the box:\n{err or out}")
            job_errors = []
            try:
                _panels_on_box(host, run_ids, version, deadline)
            except SystemExit as exc:
                job_errors.append(str(exc))
            for rid in ladder_ids:
                try:
                    _ladder_on_box(host, rid, deadline, fast=fast)
                except SystemExit as exc:
                    job_errors.append(str(exc))
            if job_errors:
                raise SystemExit("; ".join(job_errors))
            stage = "verify"
            checker = verify or (
                lambda: verify_here(verify_ids, instance_id=instance_id, deadline=deadline,
                                    agreement=False))
            checker()
            stage = "done"
        except BaseException as exc:
            error = exc
        finally:
            if host is not None:
                try:
                    clear_push_credential(host)
                except Exception:
                    pass
            if stage != "verify":
                try:
                    api.destroy(instance_id)
                except BaseException as exc:
                    print(
                        f"vast: instance {instance_id} was not destroyed: {exc}. "
                        "python3 tools/vast.py --reap",
                        file=sys.stderr)
                    if error is None:
                        error = exc
        if error is not None:
            raise error
    finally:
        if created_key:
            release_ssh_key(api, key_id, fingerprint)


def _ordered(api, sweep_path: Path, run_sweep, verify, order: list) -> None:
    """The ordering property, without SSH: verify, then destroy, including on failure."""
    instance_id = api.create(1, sweep_path.stem, int(time.time()) + 60)
    try:
        run_sweep(sweep_path)
        verify(_collected(sweep_path.stem))
    finally:
        api.destroy(instance_id)



def _terminated(signum, _frame) -> None:
    """SIGTERM as an exception, so provision's finally destroys the box
    and releases the key. A job started in the background has SIGINT
    ignored by its shell, so the interrupt that used to do this never
    arrives; the 07:23 ladder job took a kill and left its box up."""
    raise SystemExit(128 + int(signum))


def install_term_handler() -> None:
    signal.signal(signal.SIGTERM, _terminated)


def main() -> None:
    install_term_handler()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reap", action="store_true",
                        help="destroy instances whose label deadline has passed")
    parser.add_argument("--sweep", type=Path, help="provision one instance and run this sweep")
    parser.add_argument("--hours", type=float, default=None,
                        help="label deadline in hours; sweep default 4, smoke default 1, ladder default 2. The deadline covers training plus the ladder, which is the arm's wall clock: about 40 min on 32 cores")
    parser.add_argument("--min-cores", type=int, default=None,
                        help=f"effective vCPU floor for the offer; sweep and ladder default {MIN_CORES_LADDER}, smoke {MIN_CORES_SMOKE}")
    parser.add_argument("--token-file", type=Path,
                        help="fine-grained contents:write token; not the ambient gh token")
    parser.add_argument("--ladder", action="append", default=None,
                        help="ladder-only job for an existing origin/run/<id>; no training. Repeat for several runs on one rental")
    parser.add_argument("--fast", action="store_true",
                        help="with --ladder, measure rungs 8 and 9 only")
    parser.add_argument("--panel", default=None,
                        help="panel-only job: comma-separated origin/run/<id> list; no training")
    parser.add_argument("--panel-version", default="v1",
                        help="panel file under eval/panel/; default v1")
    parser.add_argument("--dry-run", action="store_true",
                        help="check pin, sweeps, key, credentials, and make gate; create nothing. With --ladder or --panel, print the plan and bill nothing")
    parser.add_argument("--supersede", action="append", default=None,
                        help="judged arm this sweep replaces after a code fix; "
                             "pair each one with --supersede-reason")
    parser.add_argument("--supersede-reason", action="append", default=None,
                        help="why that arm is superseded; one per --supersede, in order")
    parser.add_argument("--repeat", action="store_true",
                        help="an exact duplicate of a judged arm is a replication (sweep.py --repeat)")
    parser.add_argument("--smoke", action="store_true",
                        help="rent, wait for SSH, verify the box, print GPU and CUDA, destroy")
    parser.add_argument("--build", action="store_true",
                        help="with --smoke: clone the pin, make gate, compile the trainer, destroy")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.fast and not args.ladder:
        parser.error("--fast needs --ladder")
    if args.panel and args.ladder and args.dry_run:
        if args.sweep or args.smoke or args.reap or args.build:
            parser.error("--panel --ladder --dry-run takes only the run ids")
        eval_dry_run(args.panel, args.ladder, args.panel_version, fast=args.fast)
        return
    if args.panel and args.dry_run:
        if args.sweep or args.smoke or args.reap or args.build:
            parser.error("--panel --dry-run takes only the run ids")
        panel_dry_run(args.panel, args.panel_version)
        return
    if args.ladder and args.dry_run:
        if args.sweep or args.smoke or args.reap or args.build:
            parser.error("--ladder --dry-run takes only the run id")
        ladder_dry_run(args.ladder, fast=args.fast)
        return
    load_dotenv()
    key = os.environ.pop("VAST_API_KEY", "")
    pat = os.environ.pop("GITHUB_PAT", "")
    if not key:
        raise SystemExit("vast: VAST_API_KEY is not set on this machine; nothing was created")
    api = VastAPI(key)
    if args.reap:
        _reap_main(api)
        return
    if args.panel:
        if args.sweep or args.smoke or args.build:
            parser.error("--panel does not take a sweep")
        token_file, owned = materialize_token(args.token_file, pat)
        try:
            provision_panel(
                args.panel, args.panel_version,
                hours=(default_eval_hours(True, bool(args.ladder))
                       if args.hours is None else args.hours),
                token_file=token_file, key=key, api=api,
                min_cores=MIN_CORES_LADDER if args.min_cores is None else args.min_cores,
                ladders=args.ladder, fast=args.fast)
        finally:
            if owned:
                token_file.unlink(missing_ok=True)
        return
    if args.ladder:
        if args.sweep or args.smoke or args.build:
            parser.error("--ladder does not take a sweep")
        token_file, owned = materialize_token(args.token_file, pat)
        try:
            provision_ladder(
                args.ladder, hours=2 if args.hours is None else args.hours,
                token_file=token_file, key=key, api=api,
                min_cores=MIN_CORES_LADDER if args.min_cores is None else args.min_cores,
                fast=args.fast)
        finally:
            if owned:
                token_file.unlink(missing_ok=True)
        return
    if args.build and not args.smoke:
        parser.error("--build is the --smoke --build rung")
    if args.smoke:
        if args.dry_run:
            parser.error("--smoke rents one instance")
        if args.build:
            if not args.sweep:
                parser.error("--smoke --build needs --sweep for the pin")
            token_file, owned = materialize_token(args.token_file, pat)
            try:
                smoke_build(args.sweep, hours=1 if args.hours is None else args.hours,
                            token_file=token_file, key=key, api=api)
            finally:
                if owned:
                    token_file.unlink(missing_ok=True)
            return
        if args.sweep:
            parser.error("--smoke does not take a sweep")
        smoke(hours=1 if args.hours is None else args.hours, key=key, api=api)
        return
    if not args.sweep:
        parser.error("pass --sweep, --smoke, or --reap")
    token_file, owned = materialize_token(args.token_file, pat)
    try:
        ambient = None
        try:
            proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
            if proc.returncode == 0:
                ambient = proc.stdout
        except OSError:
            ambient = None
        load_contents_token(token_file, ambient)
        supersede = sweep.paired_supersede(args.supersede, args.supersede_reason)
        if args.dry_run:
            dry_run(args.sweep, api, supersede, repeat=args.repeat)
            return
        try:
            provision(args.sweep, hours=4 if args.hours is None else args.hours,
                      token_file=token_file, key=key, api=api,
                      min_cores=MIN_CORES_LADDER if args.min_cores is None else args.min_cores,
                      supersede=supersede, repeat=args.repeat)
        except SystemExit as exc:
            _exit_nonzero(exc)
    finally:
        if owned:
            token_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
