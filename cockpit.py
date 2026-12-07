"""Cockpit: live engine + machine metrics for the Inkling server (no sudo needed).

Sources: GPU utilization / GPU memory from `ioreg` (IOAccelerator PerformanceStatistics), RAM from `vm_stat`,
swap from `sysctl vm.swapusage`, engine memory from MLX, tokens / SSD reads / cache hits from the fast expert store.
Per-request stats (TTFT, prefill/decode tok/s) come from mlx-vlm's own /metrics, which the page reads directly.
"""
import re, subprocess, threading, time
from collections import deque
from pathlib import Path

import mlx.core as mx

HISTORY_S = 600  # 10 minutes at one sample per second
GB = 2**30  # memory in GB the way macOS / Activity Monitor count it (16 GB Mac = 16)
_TOTAL_RAM = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)


def _gpu():
    out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
    util = re.search(r'"Device Utilization %"=(\d+)', out)
    used = re.search(r'"In use system memory"=(\d+)', out)
    return (int(util.group(1)) if util else None), (int(used.group(1)) / GB if used else None)


def _ram():
    """Used RAM the way Activity Monitor roughly counts it: app (active+wired) + compressed."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = {k.strip().lower(): int(v.strip().rstrip(".")) for k, v in re.findall(r"^([^:]+):\s+([\d.]+)$", out, re.M)}
    used = pages.get("pages active", 0) + pages.get("pages wired down", 0) + pages.get("pages occupied by compressor", 0)
    return used * page / GB


def _internal_disk():
    """BSD name of the internal physical SSD (e.g. disk0)."""
    out = subprocess.run(["diskutil", "list", "physical"], capture_output=True, text=True).stdout
    m = re.search(r"^/dev/(disk\d+) \(internal, physical\)", out, re.M)
    return m.group(1) if m else "disk0"


_INTERNAL = _internal_disk()


def _disk():
    """Cumulative bytes read / written by the internal SSD only (IOBlockStorageDriver statistics, no sudo).

    Only the physical disk is counted: its APFS container (e.g. disk3) reports the same bytes again, and external
    drives / disk images are not the Mac's SSD.
    """
    out = subprocess.run(["ioreg", "-c", "IOBlockStorageDriver", "-r", "-w", "0", "-l"], capture_output=True, text=True).stdout
    # each driver block: a "Statistics" line, then the BSD name of the disk it drives
    for stats, bsd in re.findall(r'"Statistics" = (\{[^}]*\})(?:(?!"Statistics").)*?"BSD Name" = "(disk\d+)"', out, re.S):
        if bsd == _INTERNAL:
            r = re.search(r'"Bytes \(Read\)"=(\d+)', stats); w = re.search(r'"Bytes \(Write\)"=(\d+)', stats)
            return int(r.group(1)), int(w.group(1))
    return 0, 0


def _swap():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) / 1024 if m else 0.0  # sysctl reports MiB


class Cockpit:
    def __init__(self, state, config):
        self.state, self.config = state, config  # state["store"] appears once the model is loaded
        self.samples = deque(maxlen=HISTORY_S)
        self.started = time.time()
        self._prev = self._prev_disk = None
        threading.Thread(target=self._run, daemon=True, name="cockpit-sampler").start()

    def _counters(self):
        s = self.state.get("store")
        if s is None:
            return None
        return {"t": time.time(), "decode": s.decode_tokens, "prefill": s.prefill_tokens, "read": s.bytes_read,
                "hits": s.hits, "misses": s.misses, "pf_used": s.prefetch_used, "pf_wasted": s.prefetch_wasted}

    def _run(self):
        while True:
            t0 = time.time()
            try:
                self.samples.append(self._sample())
            except Exception as e:  # never let monitoring take the engine down
                self.samples.append({"t": t0, "error": str(e)})
            time.sleep(max(0.0, 1.0 - (time.time() - t0)))

    def _sample(self):
        gpu_util, gpu_mem = _gpu()
        row = {"t": round(time.time(), 2), "gpu_util": gpu_util, "gpu_mem_gb": gpu_mem, "ram_used_gb": round(_ram(), 2),
               "swap_gb": round(_swap(), 2), "engine_gb": round(mx.get_active_memory() / GB, 2),
               "engine_peak_gb": round(mx.get_peak_memory() / GB, 2)}
        disk, t = _disk(), time.time()
        if self._prev_disk:  # whole-machine disk traffic: swap, prefix cache, other apps (engine expert reads are separate)
            dt = max(t - self._prev_disk[2], 1e-3)
            row.update(disk_read_mbps=round((disk[0] - self._prev_disk[0]) / dt / 1e6, 1),
                       disk_write_mbps=round((disk[1] - self._prev_disk[1]) / dt / 1e6, 1))
        self._prev_disk = (*disk, t)
        cur, prev = self._counters(), self._prev
        if cur and prev:
            dt = max(cur["t"] - prev["t"], 1e-3)
            looked = (cur["hits"] - prev["hits"]) + (cur["misses"] - prev["misses"])
            missed = cur["misses"] - prev["misses"]
            row.update(decode_tps=round((cur["decode"] - prev["decode"]) / dt, 2),
                       prefill_tps=round((cur["prefill"] - prev["prefill"]) / dt, 2),
                       ssd_mbps=round((cur["read"] - prev["read"]) / dt / 1e6, 1),
                       hit_pct=round(100 * (cur["hits"] - prev["hits"]) / looked, 1) if looked else None,
                       prefetch_pct=round(100 * (cur["pf_used"] - prev["pf_used"]) / missed, 1) if missed else None)
            fetched = (cur["pf_used"] - prev["pf_used"]) + (cur["pf_wasted"] - prev["pf_wasted"])
            row["prefetch_precision_pct"] = round(100 * (cur["pf_used"] - prev["pf_used"]) / fetched, 1) if fetched else None
        self._prev = cur
        return row

    def snapshot(self):
        s = self.state.get("store")
        return {"uptime_s": round(time.time() - self.started), "total_ram_gb": round(_TOTAL_RAM / GB, 1),
                "config": self.config, "store": s.stats() if s else None, "samples": list(self.samples)}


def install(app, state, config):
    from fastapi.responses import HTMLResponse, JSONResponse
    cockpit = Cockpit(state, config)
    page = Path(__file__).with_name("cockpit.html")

    @app.get("/cockpit", include_in_schema=False)
    def cockpit_page():
        return HTMLResponse(page.read_text())

    @app.get("/cockpit/metrics", include_in_schema=False)
    def cockpit_metrics():
        return JSONResponse(cockpit.snapshot())

    return cockpit
