"""Optional process telemetry; unavailable statistics must not stop training."""


def process_memory_usage():
    """Return memory in MiB, or None fields when psutil is unavailable."""
    unavailable = {"rss": None, "vms": None, "shared": None}
    try:
        import psutil
    except ImportError:
        return unavailable
    try:
        memory = psutil.Process().memory_info()
    except (psutil.Error, OSError):
        return unavailable
    return {
        "rss": memory.rss / (1024 ** 2),
        "vms": memory.vms / (1024 ** 2),
        "shared": getattr(memory, "shared", 0) / (1024 ** 2),
    }
