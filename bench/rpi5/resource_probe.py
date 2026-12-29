"""Memory, temperature and clock readings; missing sensors give NaN."""
import os
import platform
import subprocess
import threading

NAN = float("nan")


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def peak_mb():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class C(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                "peak", "now", "a", "b", "c", "d", "page", "peak_page")]
        c = C()
        c.cb = ctypes.sizeof(c)
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(C), wintypes.DWORD]
        k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.peak / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def threads():
    s = _read("/proc/self/status")
    for x in s.splitlines():
        if x.startswith("Threads:"):
            return int(x.split()[1])
    return threading.active_count()


def thermal():
    t, f = _read("/sys/class/thermal/thermal_zone0/temp"), _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    try:
        th = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout.strip().split("=")[-1]
    except (OSError, subprocess.TimeoutExpired):
        th = ""
    return dict(temperature_c=float(t) / 1000 if t.strip() else NAN, clock_mhz=float(f) / 1000 if f.strip() else NAN, throttled=th)


def cpu_name():
    m = _read("/proc/device-tree/model").strip("\0\n")
    if m:
        return m
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return platform.processor()


def memory_gb():
    if os.name == "nt":
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]
        m = M()
        m.n = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.a / 2 ** 30, 1)
    return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
