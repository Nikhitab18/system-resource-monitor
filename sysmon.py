#!/usr/bin/env python3

import time
import csv
import argparse
import threading
from collections import deque
from datetime import datetime
import os

import psutil
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.animation import FuncAnimation

SAMPLE_INTERVAL = 1.0
LOG_FILE = "sysmon_log.csv"
MAX_POINTS_DISPLAY = 300

CSV_FIELDS = [
    "timestamp",
    "cpu_percent",
    "mem_percent",
    "mem_used_bytes",
    "mem_available_bytes",
    "disk_read_bytes_per_sec",
    "disk_write_bytes_per_sec",
    "net_bytes_sent_per_sec",
    "net_bytes_recv_per_sec"
]

def human_bytes(n):
    try:
        n = float(n)
    except Exception:
        return str(n)
    for unit in ['B','KB','MB','GB','TB']:
        if abs(n) < 1024.0:
            return f"{n:3.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"

class SysMonitor:
    def __init__(self, interval=SAMPLE_INTERVAL, logfile=LOG_FILE):
        self.interval = interval
        self.logfile = logfile
        self._stop_event = threading.Event()
        self._prev_disk = psutil.disk_io_counters()
        self._prev_net = psutil.net_io_counters()
        self._prev_time = time.time()
        self.timestamps = deque(maxlen=MAX_POINTS_DISPLAY)
        self.cpu = deque(maxlen=MAX_POINTS_DISPLAY)
        self.mem = deque(maxlen=MAX_POINTS_DISPLAY)
        self.disk_read = deque(maxlen=MAX_POINTS_DISPLAY)
        self.disk_write = deque(maxlen=MAX_POINTS_DISPLAY)
        self.net_sent = deque(maxlen=MAX_POINTS_DISPLAY)
        self.net_recv = deque(maxlen=MAX_POINTS_DISPLAY)
        if not os.path.exists(self.logfile):
            with open(self.logfile, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()

    def sample_once(self):
        now = time.time()
        ts = datetime.fromtimestamp(now)
        cpu_pct = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        mem_pct = vm.percent
        mem_used = vm.used
        mem_avail = vm.available
        cur_disk = psutil.disk_io_counters()
        cur_net = psutil.net_io_counters()
        dt = now - self._prev_time if self._prev_time else self.interval
        dt = max(dt, 1e-6)
        read_bytes = (cur_disk.read_bytes - self._prev_disk.read_bytes) / dt
        write_bytes = (cur_disk.write_bytes - self._prev_disk.write_bytes) / dt
        net_sent_bps = (cur_net.bytes_sent - self._prev_net.bytes_sent) / dt
        net_recv_bps = (cur_net.bytes_recv - self._prev_net.bytes_recv) / dt
        self._prev_disk = cur_disk
        self._prev_net = cur_net
        self._prev_time = now
        self.timestamps.append(ts)
        self.cpu.append(cpu_pct)
        self.mem.append(mem_pct)
        self.disk_read.append(read_bytes)
        self.disk_write.append(write_bytes)
        self.net_sent.append(net_sent_bps)
        self.net_recv.append(net_recv_bps)
        with open(self.logfile, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow({
                "timestamp": ts.isoformat(),
                "cpu_percent": f"{cpu_pct:.2f}",
                "mem_percent": f"{mem_pct:.2f}",
                "mem_used_bytes": int(mem_used),
                "mem_available_bytes": int(mem_avail),
                "disk_read_bytes_per_sec": int(read_bytes),
                "disk_write_bytes_per_sec": int(write_bytes),
                "net_bytes_sent_per_sec": int(net_sent_bps),
                "net_bytes_recv_per_sec": int(net_recv_bps)
            })
        return {
            "timestamp": ts,
            "cpu_percent": cpu_pct,
            "mem_percent": mem_pct,
            "mem_used_bytes": mem_used,
            "mem_available_bytes": mem_avail,
            "disk_read_bps": read_bytes,
            "disk_write_bps": write_bytes,
            "net_sent_bps": net_sent_bps,
            "net_recv_bps": net_recv_bps
        }

    def run(self):
        print(f"[sysmon] Starting sampling every {self.interval} s -> logging to {self.logfile}")
        try:
            while not self._stop_event.is_set():
                sample = self.sample_once()
                print(f"{sample['timestamp'].strftime('%H:%M:%S')}  CPU:{sample['cpu_percent']:.0f}%  MEM:{sample['mem_percent']:.0f}%  "
                      f"R:{human_bytes(sample['disk_read_bps'])}/s  W:{human_bytes(sample['disk_write_bps'])}/s  "
                      f"S:{human_bytes(sample['net_sent_bps'])}/s  R:{human_bytes(sample['net_recv_bps'])}/s")
                time.sleep(self.interval)
        except KeyboardInterrupt:
            print("\n[sysmon] Interrupted by user, stopping.")
        except Exception as e:
            print(f"[sysmon] Exception: {e}")
        finally:
            self._stop_event.set()

    def stop(self):
        self._stop_event.set()

def live_plot(monitor: SysMonitor):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax_cpu, ax_mem, ax_io = axes
    l_cpu, = ax_cpu.plot([], [], label="CPU %")
    ax_cpu.set_ylabel("CPU %")
    ax_cpu.set_ylim(0, 100)
    ax_cpu.legend(loc="upper left")
    l_mem, = ax_mem.plot([], [], label="Mem %")
    ax_mem.set_ylabel("Memory %")
    ax_mem.set_ylim(0, 100)
    ax_mem.legend(loc="upper left")
    l_disk_r, = ax_io.plot([], [], label="Disk read B/s")
    l_disk_w, = ax_io.plot([], [], label="Disk write B/s")
    l_net_s, = ax_io.plot([], [], label="Net sent B/s", linestyle="--")
    l_net_r, = ax_io.plot([], [], label="Net recv B/s", linestyle="--")
    ax_io.set_ylabel("B/s")
    ax_io.legend(loc="upper left")
    ax_io.grid(True)

    def init():
        for ln in (l_cpu, l_mem, l_disk_r, l_disk_w, l_net_s, l_net_r):
            ln.set_data([], [])
        return (l_cpu, l_mem, l_disk_r, l_disk_w, l_net_s, l_net_r)

    def update(frame):
        if len(monitor.timestamps) == 0:
            return init()
        xs = list(monitor.timestamps)
        xnums = mdates.date2num(xs)
        l_cpu.set_data(xnums, list(monitor.cpu))
        l_mem.set_data(xnums, list(monitor.mem))
        l_disk_r.set_data(xnums, list(monitor.disk_read))
        l_disk_w.set_data(xnums, list(monitor.disk_write))
        l_net_s.set_data(xnums, list(monitor.net_sent))
        l_net_r.set_data(xnums, list(monitor.net_recv))
        ax_cpu.set_xlim(xnums[0], xnums[-1])
        ax_mem.set_xlim(xnums[0], xnums[-1])
        ax_io.set_xlim(xnums[0], xnums[-1])
        all_io = list(monitor.disk_read) + list(monitor.disk_write) + list(monitor.net_sent) + list(monitor.net_recv)
        max_io = max(1, max(all_io))
        ax_io.set_ylim(0, max_io * 1.2)
        ax_io.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
        fig.autofmt_xdate()
        return (l_cpu, l_mem, l_disk_r, l_disk_w, l_net_s, l_net_r)

    ani = FuncAnimation(fig, update, init_func=init, interval=int(monitor.interval * 1000))
    plt.tight_layout()
    plt.show()

def plot_from_csv(csvfile):
    df = pd.read_csv(csvfile, parse_dates=["timestamp"]) if os.path.exists(csvfile) else pd.DataFrame()
    if df.empty:
        print("[plot] CSV is empty or not found.")
        return
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax_cpu, ax_mem, ax_io = axes
    ax_cpu.plot(df["timestamp"], df["cpu_percent"].astype(float))
    ax_cpu.set_ylabel("CPU %")
    ax_cpu.set_title("CPU Utilization")
    ax_mem.plot(df["timestamp"], df["mem_percent"].astype(float))
    ax_mem.set_ylabel("Memory %")
    ax_mem.set_title("Memory Utilization")
    ax_io.plot(df["timestamp"], df["disk_read_bytes_per_sec"].astype(float), label="Disk read B/s")
    ax_io.plot(df["timestamp"], df["disk_write_bytes_per_sec"].astype(float), label="Disk write B/s")
    ax_io.plot(df["timestamp"], df["net_bytes_sent_per_sec"].astype(float), label="Net sent B/s", linestyle="--")
    ax_io.plot(df["timestamp"], df["net_bytes_recv_per_sec"].astype(float), label="Net recv B/s", linestyle="--")
    ax_io.set_ylabel("B/s")
    ax_io.legend()
    ax_io.set_title("I/O and Network (bytes/sec)")
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Simple System Resource Monitor")
    parser.add_argument("--interval", "-i", type=float, default=SAMPLE_INTERVAL, help="Sampling interval (seconds)")
    parser.add_argument("--log-file", "-o", default=LOG_FILE, help="CSV log filename")
    parser.add_argument("--log-only", action="store_true", help="Run monitor and log only (no plots)")
    parser.add_argument("--plot", "-p", default=None, help="Plot an existing CSV file and exit")
    args = parser.parse_args()

    if args.plot:
        plot_from_csv(args.plot)
        return

    monitor = SysMonitor(interval=args.interval, logfile=args.log_file)
    sampling_thread = threading.Thread(target=monitor.run, daemon=True)
    sampling_thread.start()

    try:
        if args.log_only:
            while sampling_thread.is_alive():
                time.sleep(1)
        else:
            live_plot(monitor)
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()
        sampling_thread.join(timeout=2)
        print("[sysmon] Exiting.")

if __name__ == "__main__":
    main()