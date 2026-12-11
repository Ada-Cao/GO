"""Persist method-independent, stratified client participation schedules."""

import csv
import fcntl
import hashlib
import io
import json
import os
import random
import tempfile
from pathlib import Path


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = stream.name
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _settings(config, malicious_clients):
    attack, options = config.atk_config, config.client_schedule
    settings = {
        "version": 1,
        "dataset": config.dataset.upper(),
        "num_clients": int(config.num_clients),
        "num_clients_per_round": int(config.num_clients_per_round),
        "adversary_selection": str(attack.adversary_selection),
        "adversary_seed": attack.get("adversary_seed"),
        "client_selection_seed": config.get("client_selection_seed"),
        "malicious_clients": list(malicious_clients),
        "start_round": int(options.start_round),
        "num_rounds": int(options.num_rounds),
        "poison_start_round": int(attack.poison_start_round),
        "poison_end_round": int(attack.poison_end_round),
        "poison_interval": int(attack.poison_interval),
        "num_adversaries_per_round": int(attack.num_adversaries_per_round),
    }
    if settings["adversary_seed"] is None or settings["client_selection_seed"] is None:
        raise ValueError("Shared schedules require explicit adversary_seed and client_selection_seed")
    settings["adversary_seed"] = int(settings["adversary_seed"])
    settings["client_selection_seed"] = int(settings["client_selection_seed"])
    pool = settings["malicious_clients"]
    population, per_round = settings["num_clients"], settings["num_clients_per_round"]
    attackers = settings["num_adversaries_per_round"]
    if (any(type(cid) is not int or not 0 <= cid < population for cid in pool)
            or len(set(pool)) != len(pool)):
        raise ValueError("Invalid malicious client pool for shared schedule")
    if not 1 <= attackers <= min(len(pool), per_round) or per_round > population:
        raise ValueError("Invalid per-round client counts for shared schedule")
    if population - len(pool) < per_round - attackers:
        raise ValueError("Not enough honest clients for stratified sampling")
    first, end = settings["start_round"], settings["start_round"] + settings["num_rounds"] - 1
    if (first < 1 or settings["num_rounds"] < 1 or settings["poison_interval"] < 1
            or not first <= settings["poison_start_round"] <= settings["poison_end_round"] <= end):
        raise ValueError("Shared schedule must cover the complete attack window")
    return settings


def _poison_round(settings, number):
    return (settings["poison_start_round"] <= number <= settings["poison_end_round"]
            and (number - settings["poison_start_round"]) % settings["poison_interval"] == 0)


def _generate(settings):
    rng = random.Random(settings["client_selection_seed"])
    population = list(range(settings["num_clients"]))
    pool = settings["malicious_clients"]
    pool_set = set(pool)
    honest = [cid for cid in population if cid not in pool_set]
    rows = []
    for number in range(settings["start_round"], settings["start_round"] + settings["num_rounds"]):
        if _poison_round(settings, number):
            malicious = rng.sample(pool, settings["num_adversaries_per_round"])
            benign = rng.sample(honest, settings["num_clients_per_round"] - len(malicious))
        else:
            malicious = []
            benign = rng.sample(population, settings["num_clients_per_round"])
        rows.append({"round": number, "malicious_clients": malicious, "benign_clients": benign})
    body = {"settings": settings, "rounds": rows}
    return {**body, "sha256": _digest(body)}


def _validate(payload, settings):
    if not isinstance(payload, dict) or payload.get("settings") != settings:
        raise ValueError("Shared client schedule settings do not match this experiment")
    body = {"settings": payload["settings"], "rounds": payload.get("rounds")}
    if payload.get("sha256") != _digest(body):
        raise ValueError("Shared client schedule checksum mismatch")
    rows = payload["rounds"]
    if not isinstance(rows, list) or len(rows) != settings["num_rounds"]:
        raise ValueError("Shared client schedule has an incorrect number of rounds")
    pool = set(settings["malicious_clients"])
    for number, row in enumerate(rows, settings["start_round"]):
        if not isinstance(row, dict) or row.get("round") != number:
            raise ValueError("Shared client schedule has missing or unordered rounds")
        malicious, benign = row.get("malicious_clients"), row.get("benign_clients")
        if not isinstance(malicious, list) or not isinstance(benign, list):
            raise ValueError(f"Invalid client lists at round {number}")
        selected = malicious + benign
        if (len(selected) != settings["num_clients_per_round"]
                or any(type(cid) is not int or not 0 <= cid < settings["num_clients"] for cid in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError(f"Invalid or duplicate clients at round {number}")
        count = settings["num_adversaries_per_round"] if _poison_round(settings, number) else 0
        if len(malicious) != count or not set(malicious) <= pool:
            raise ValueError(f"Invalid malicious client assignment at round {number}")
        if count and not pool.isdisjoint(benign):
            raise ValueError(f"Malicious client assigned an honest role during attack round {number}")


def load_or_create_schedule(config, malicious_clients, run_start):
    """Load a canonical JSON; concurrent creators serialize on a process lock."""
    settings = _settings(config, malicious_clients)
    run_end = run_start + int(config.num_rounds)
    if (run_start < settings["start_round"]
            or run_end > settings["start_round"] + settings["num_rounds"]):
        raise ValueError("Requested run is outside the shared client schedule horizon")
    configured_path = config.client_schedule.get("path")
    if configured_path:
        path = Path(configured_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Explicit shared client schedule does not exist: {path}")
    else:
        filename = (f"{settings['dataset'].lower()}_pool{settings['adversary_seed']}_"
                    f"round{settings['client_selection_seed']}_{_digest(settings)[:12]}.json")
        path = (Path(config.client_schedule.directory) / filename).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                payload = json.load(stream)
            _validate(payload, settings)
            created = False
        else:
            payload = _generate(settings)
            _validate(payload, settings)
            atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            created = True
        # CSV is a readable export of the authoritative JSON, never an input.
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["round", "phase", "malicious_clients", "benign_clients"])
        for row in payload["rounds"]:
            writer.writerow([row["round"], "attack" if row["malicious_clients"] else "clean",
                             " ".join(map(str, row["malicious_clients"])),
                             " ".join(map(str, row["benign_clients"]))])
        csv_path = path.with_suffix(".csv")
        if not csv_path.exists() or csv_path.read_bytes() != buffer.getvalue().encode("utf-8"):
            atomic_write(csv_path, buffer.getvalue())
    return payload, path, created
