"""Describe this machine for local inference planning.

Reads OS interfaces only (procfs/sysfs, sysctl, Win32 memory status, registry).
Starts no subprocess, opens no network connection and writes nothing.
Every field it cannot read is reported as null rather than guessed.
"""
import ctypes
import ctypes.util
import glob
import hashlib
import json
import os
import platform
import sys

GIB = 1024 ** 3
INTERESTING_FLAGS = ("avx", "avx2", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile",
                     "amx_int8", "f16c", "fma", "asimd", "asimddp", "i8mm", "sve", "sve2", "bf16")
GPU_VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}


def _read(path, limit=1 << 20):
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.read(limit)
    except OSError:
        return None


def linux_memory(meminfo=None):
    text = meminfo if meminfo is not None else _read("/proc/meminfo")
    values = {}
    for line in (text or "").splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if len(parts) >= 1 and parts[0].isdigit():
            values[name] = int(parts[0]) * (1024 if parts[1:2] == ["kB"] else 1)
    return values.get("MemTotal"), values.get("MemAvailable")


def linux_cpu(cpuinfo=None):
    text = cpuinfo if cpuinfo is not None else _read("/proc/cpuinfo", 8 << 20)
    name, flags, cores = None, set(), set()
    physical = core = None
    for line in (text or "").splitlines():
        key, _, value = (part.strip() for part in line.partition(":"))
        if key in ("model name", "Model", "Hardware") and not name:
            name = value or None
        elif key in ("flags", "Features") and not flags:
            flags = set(value.split())
        elif key == "physical id":
            physical = value
        elif key == "core id":
            core = value
        elif not line.strip():
            if core is not None:
                cores.add((physical, core))
            physical = core = None
    if core is not None:
        cores.add((physical, core))
    return name, sorted(f for f in INTERESTING_FLAGS if f in flags), len(cores) or None


def linux_gpus(root="/sys/class/drm"):
    found = []
    for card in sorted(glob.glob(os.path.join(root, "card[0-9]*"))):
        if "-" in os.path.basename(card):
            continue  # connector entries such as card0-HDMI-A-1
        vendor = (_read(os.path.join(card, "device", "vendor")) or "").strip().lower()
        if vendor not in GPU_VENDORS:
            continue
        vram = (_read(os.path.join(card, "device", "mem_info_vram_total")) or "").strip()
        found.append({"vendor": GPU_VENDORS[vendor],
                      "vram_bytes": int(vram) if vram.isdigit() else None})
    for info in sorted(glob.glob("/proc/driver/nvidia/gpus/*/information")):
        for line in (_read(info) or "").splitlines():
            if line.startswith("Model:"):
                found.append({"vendor": "nvidia", "name": line.split(":", 1)[1].strip(),
                              "vram_bytes": None})
    return found


def _sysctl(name, kind):
    path = ctypes.util.find_library("c")
    if not path:
        return None
    libc = ctypes.CDLL(path)
    size = ctypes.c_size_t(0)
    if libc.sysctlbyname(name.encode(), None, ctypes.byref(size), None, 0) != 0:
        return None
    buffer = ctypes.create_string_buffer(size.value)
    if libc.sysctlbyname(name.encode(), buffer, ctypes.byref(size), None, 0) != 0:
        return None
    if kind == "str":
        return buffer.value.decode("utf-8", "replace") or None
    return int.from_bytes(buffer.raw[:size.value], sys.byteorder)


def windows_memory():
    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None, None
    return status.ullTotalPhys, status.ullAvailPhys


def windows_cpu():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip() or None
    except OSError:
        return None


def reserve_bytes(total):
    """Memory kept back for the OS and the user's other apps (policy, not measurement)."""
    return max(4 * GIB, total // 4)


def detect():
    system, machine = platform.system(), platform.machine().lower()
    result = {"schema": 1, "os": system, "os_release": platform.release(),
              "architecture": machine, "cpu": None, "logical_cpus": os.cpu_count(),
              "physical_cores": None, "cpu_features": [], "memory_total_bytes": None,
              "memory_available_bytes": None, "unified_memory": False, "gpus": []}
    try:
        if system == "Linux":
            result["memory_total_bytes"], result["memory_available_bytes"] = linux_memory()
            result["cpu"], result["cpu_features"], result["physical_cores"] = linux_cpu()
            result["gpus"] = linux_gpus()
        elif system == "Darwin":
            result["memory_total_bytes"] = _sysctl("hw.memsize", "int")
            result["cpu"] = _sysctl("machdep.cpu.brand_string", "str")
            result["physical_cores"] = _sysctl("hw.physicalcpu", "int")
            result["unified_memory"] = machine == "arm64"
            if result["unified_memory"]:
                result["gpus"] = [{"vendor": "apple", "name": "integrated (Metal)",
                                   "vram_bytes": None, "shares_system_memory": True}]
        elif system == "Windows":
            result["memory_total_bytes"], result["memory_available_bytes"] = windows_memory()
            result["cpu"] = windows_cpu()
    except (OSError, AttributeError, ValueError):
        pass  # leave unreadable fields null
    total = result["memory_total_bytes"]
    result["inference_budget_bytes"] = max(0, total - reserve_bytes(total)) if total else None
    result["device_profile"] = profile_id(result)
    result["measured_inference"] = False
    return result


def profile_id(info):
    """Stable label for select_model --device-profile. Identifies, does not attest."""
    fields = {k: info.get(k) for k in ("os", "architecture", "cpu", "logical_cpus",
                                         "memory_total_bytes", "gpus")}
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:10]
    ram = info.get("memory_total_bytes")
    ram_label = str(round(ram / GIB)) + "gib" if ram else "unknown-ram"
    return "-".join([str(info.get("os") or "os").lower(), info.get("architecture") or "arch",
                     ram_label, digest])
