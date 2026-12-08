"""Tk / Matplotlib desktop front-end. Imported lazily: needs the ``gui`` extra."""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import APP_NAME, AUTHOR, LOCATION, LOG, RELEASE, YEAR, __version__
from .audio import (MAX_FREQ_VIEW, noise_rating, read_audio, sf, spectrogram_db,
                    waveform_envelope, write_audio)
from .cli import format_metrics, format_voice
from .denoise import denoise
from .live import UPDATE_S, LiveAnalyzer, LiveWorker
from .loudness import limit_peak, match_loudness, normalize_loudness
from .voice import VoiceResult, analyze_voice, pick_best

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional audio backend
    sd = None


BG, PANEL, FG, ACCENT, RED = "#12141a", "#1b1e27", "#e6e9ef", "#00d1b2", "#ff4d5e"
MALE_C, FEMALE_C, WARN_C = "#4da3ff", "#ff7ab8", "#ffd166"


def run_gui() -> None:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.colors import ListedColormap

    def dark_ax(ax, title, xl="", yl=""):
        ax.clear()
        ax.set_facecolor("#0c0e13")
        ax.set_title(title, color=FG, fontsize=10, loc="left", fontweight="bold")
        ax.set_xlabel(xl, color="#9aa1b5", fontsize=9)
        ax.set_ylabel(yl, color="#9aa1b5", fontsize=9)
        ax.tick_params(colors="#9aa1b5", labelsize=8)
        ax.grid(color="#2a2f3d", lw=0.5)
        for sp in ax.spines.values():
            sp.set_color("#2a2f3d")

    def style_legend(leg):
        for tx in leg.get_texts():
            tx.set_color(FG)

    def voice_color(v: Optional[VoiceResult]) -> str:
        return ({"MALE": MALE_C, "FEMALE": FEMALE_C, "UNCERTAIN": WARN_C}.get(v.label, "#b7bdd0")
                if v else "#b7bdd0")

    # ======================================================================
    class LiveTab(ttk.Frame):
        """Real-time microphone analysis: voice type, F0 track, F1-F4, noise level."""

        def __init__(self, master):
            super().__init__(master)
            self.analyzer = None
            self.stream = None
            self.running = False
            self.style = ttk.Style()
            self.devices = self._list_devices()
            self._build_controls()
            self._build_body()

        @staticmethod
        def _list_devices():
            out = []
            if sd is None:
                return out
            try:
                for i, d in enumerate(sd.query_devices()):
                    if d["max_input_channels"] > 0:
                        out.append((i, f"{i}: {d['name']}"))
            except Exception:
                LOG.exception("could not enumerate audio devices")
            return out

        def _build_controls(self):
            top = ttk.Frame(self, style="Panel.TFrame")
            top.pack(fill="x", padx=18, pady=(10, 6))
            tk.Label(top, text="Input device", bg=PANEL, fg=FG,
                     font=("Segoe UI", 10)).pack(side="left", padx=(12, 6), pady=10)
            self.combo = ttk.Combobox(top, state="readonly", width=46,
                                      values=[d[1] for d in self.devices])
            default = None
            if sd is not None:
                try:
                    default = sd.default.device[0]
                except Exception:
                    default = None
            if self.devices:
                self.combo.current(next((k for k, d in enumerate(self.devices) if d[0] == default), 0))
            self.combo.pack(side="left", padx=6)
            self.btn = ttk.Button(top, text="● Start live analysis", style="Accent.TButton",
                                  command=self.toggle)
            self.btn.pack(side="left", padx=12)
            self.status = tk.StringVar(value="Press start and speak into the microphone.")
            tk.Label(top, textvariable=self.status, bg=PANEL, fg="#b7bdd0",
                     font=("Segoe UI", 10)).pack(side="left", padx=10)

        def _build_body(self):
            body = ttk.Frame(self)
            body.pack(fill="both", expand=True, padx=18, pady=4)

            self.fig = Figure(figsize=(8, 6.4), facecolor=BG)
            gs = self.fig.add_gridspec(3, 1, height_ratios=[2.0, 1.1, 0.9], hspace=0.62,
                                       left=0.09, right=0.98, top=0.95, bottom=0.08)
            self.ax_s = self.fig.add_subplot(gs[0])
            self.ax_p = self.fig.add_subplot(gs[1])
            self.ax_l = self.fig.add_subplot(gs[2])

            dark_ax(self.ax_s, "LIVE SPECTRUM & VOCAL-TRACT ENVELOPE   (dashed = median formants, last ~3 s)",
                    "Frequency (Hz)", "Level (dBFS)")
            self.ax_s.set_xlim(0, 5000)
            self.ax_s.set_ylim(-110, -10)
            self.ln_spec, = self.ax_s.plot([], [], color="#ff9f43", lw=1.0, label="Spectrum")
            self.ln_env, = self.ax_s.plot([], [], color=ACCENT, lw=2.0, label="Envelope (LPC)")
            self.f_lines = [self.ax_s.axvline(0, color="#7df9ff", ls="--", lw=1.1, visible=False)
                            for _ in range(4)]
            self.f_txt = [self.ax_s.text(0, -14, "", color="#7df9ff", fontsize=9, fontweight="bold",
                                         va="top", visible=False) for _ in range(4)]
            style_legend(self.ax_s.legend(loc="upper right", facecolor="#12141a",
                                          edgecolor="#2a2f3d", fontsize=8))

            dark_ax(self.ax_p, "PITCH TRACK (F0)  -  blue band: typical male, pink band: typical female",
                    "Time (s)", "Hz")
            self.ax_p.axhspan(85, 155, color=MALE_C, alpha=0.12, lw=0)
            self.ax_p.axhspan(165, 255, color=FEMALE_C, alpha=0.12, lw=0)
            self.ax_p.set_xlim(-10, 0)
            self.ax_p.set_ylim(50, 520)
            self.ln_f0, = self.ax_p.plot([], [], color=WARN_C, lw=1.6, marker="o", ms=2.5)

            dark_ax(self.ax_l, "SIGNAL LEVEL vs NOISE FLOOR (last 10 s)", "Time (s)", "dBFS")
            self.ax_l.set_xlim(-10, 0)
            self.ax_l.set_ylim(-100, 0)
            self.ln_lvl, = self.ax_l.plot([], [], color=ACCENT, lw=1.3, label="Signal level")
            self.ln_noi, = self.ax_l.plot([], [], color=RED, lw=1.6, label="Noise floor")
            style_legend(self.ax_l.legend(loc="upper left", facecolor="#12141a",
                                          edgecolor="#2a2f3d", fontsize=8))

            self.canvas = FigureCanvasTkAgg(self.fig, master=body)
            self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

            side = ttk.Frame(body, style="Panel.TFrame", width=320)
            side.pack(side="right", fill="y", padx=(10, 0))
            side.pack_propagate(False)

            def cap(text):
                tk.Label(side, text=text, bg=PANEL, fg="#8a91a5",
                         font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=16, pady=(12, 0))

            cap("DETECTED VOICE")
            self.lbl_gender = tk.Label(side, text="—", bg=PANEL, fg="#b7bdd0",
                                       font=("Segoe UI", 30, "bold"))
            self.lbl_gender.pack(anchor="w", padx=16)
            self.lbl_conf = tk.Label(side, text="Waiting for voice...", bg=PANEL, fg="#b7bdd0",
                                     font=("Segoe UI", 10))
            self.lbl_conf.pack(anchor="w", padx=16)
            self.lbl_phon = tk.Label(side, text="", bg=PANEL, fg=WARN_C,
                                     font=("Segoe UI", 10, "bold"), wraplength=285, justify="left")
            self.lbl_phon.pack(anchor="w", padx=16, pady=(2, 0))

            cap("PITCH, FORMANTS & ANATOMY")
            grid = tk.Frame(side, bg=PANEL)
            grid.pack(fill="x", padx=16, pady=(4, 0))
            self.val = {}
            rows = (("f0", "F0 (pitch)", WARN_C), ("f1", "F1", "#7df9ff"), ("f2", "F2", "#7df9ff"),
                    ("f3", "F3", "#7df9ff"), ("f4", "F4", "#7df9ff"),
                    ("vtl", "Vocal tract", "#c3a6ff"), ("h1h2", "H1-H2", "#c3a6ff"))
            for r, (key, name, color) in enumerate(rows):
                tk.Label(grid, text=name, bg=PANEL, fg="#b7bdd0", font=("Segoe UI", 10),
                         width=11, anchor="w").grid(row=r, column=0, sticky="w", pady=1)
                self.val[key] = tk.Label(grid, text="-", bg=PANEL, fg=color,
                                         font=("Consolas", 14, "bold"), anchor="e", width=10)
                self.val[key].grid(row=r, column=1, sticky="e")

            cap("NOISE LEVEL")
            self.style.configure("Noise.Horizontal.TProgressbar", troughcolor="#2a2f3d",
                                 background="#3ddc84", thickness=14, borderwidth=0)
            self.pb_noise = ttk.Progressbar(side, maximum=100, style="Noise.Horizontal.TProgressbar")
            self.pb_noise.pack(fill="x", padx=16, pady=(4, 2))
            self.lbl_noise = tk.Label(side, text="-", bg=PANEL, fg=FG, font=("Segoe UI", 11, "bold"))
            self.lbl_noise.pack(anchor="w", padx=16)

            cap("SIGNAL LEVEL")
            self.pb_level = ttk.Progressbar(side, maximum=100)
            self.pb_level.pack(fill="x", padx=16, pady=(4, 2))
            self.lbl_level = tk.Label(side, text="-", bg=PANEL, fg=FG, font=("Segoe UI", 11, "bold"))
            self.lbl_level.pack(anchor="w", padx=16)
            self.lbl_snr = tk.Label(side, text="SNR: -", bg=PANEL, fg="#b7bdd0", font=("Segoe UI", 10))
            self.lbl_snr.pack(anchor="w", padx=16, pady=(2, 0))

            tk.Label(side, text="Decision = vocal-tract length (formants) first,\npitch second. A man in falsetto has a high F0\nbut a long vocal tract -> still MALE + falsetto.",
                     bg=PANEL, fg="#6c7388", font=("Segoe UI", 8), justify="left").pack(
                         anchor="w", padx=16, pady=(10, 8), side="bottom")

        # ---- control -------------------------------------------------------
        def toggle(self):
            self.stop() if self.running else self.start()

        def start(self):
            if sd is None:
                return messagebox.showerror("Error", "sounddevice / audio backend not available.")
            if not self.devices:
                return messagebox.showerror("Error", "No input device found.")
            dev = self.devices[max(self.combo.current(), 0)][0]
            try:
                sr = int(sd.query_devices(dev)["default_samplerate"])
                an = LiveAnalyzer(sr)
                self.stream = sd.InputStream(device=dev, channels=1, samplerate=sr, dtype="float32",
                                             blocksize=1024, callback=lambda d, f, t, s: an.push(d[:, 0]))
                self.stream.start()
                self.analyzer = an
                self.worker = LiveWorker(an).start()          # analysis runs off the GUI thread
            except Exception as e:
                self.stream = None
                LOG.exception("microphone error")
                return messagebox.showerror("Microphone error", str(e))
            self.running = True
            self.btn.config(text="■ Stop live analysis")
            self.combo.config(state="disabled")
            self.status.set(f"Listening...  ({sr} Hz)")
            self._tick()

        def stop(self):
            was_running = self.running
            self.running = False
            worker = getattr(self, "worker", None)
            if worker is not None:
                worker.stop()
                self.worker = None
            if self.stream is not None:
                try:
                    self.stream.stop()
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None
            self.btn.config(text="● Start live analysis")
            self.combo.config(state="readonly")
            if was_running:
                self.status.set("Stopped.")

        def _tick(self):
            if not self.running:
                return
            try:
                res = self.worker.latest() if getattr(self, "worker", None) is not None else None
                if res is not None:
                    self._render(res)
            except Exception as e:  # keep the live view alive
                LOG.exception("live analysis error")
                self.status.set(f"Analysis error: {e}")
            self.after(int(UPDATE_S * 1000), self._tick)

        # ---- rendering -----------------------------------------------------
        def _render(self, r):
            self.ln_spec.set_data(r["spec_f"], r["spec_db"])
            if r["env_db"] is not None:
                self.ln_env.set_data(r["env_f"], r["env_db"])
            else:
                self.ln_env.set_data([], [])

            v = r["voice"]
            forms = v.formants if (v and v.f3 is not None) else None
            for i, (ln, tx) in enumerate(zip(self.f_lines, self.f_txt)):
                if forms and forms[i] is not None:
                    ln.set_xdata([forms[i], forms[i]])
                    ln.set_visible(True)
                    tx.set_position((forms[i] + 40, -14))
                    tx.set_text(f"F{i + 1} {forms[i]:.0f}")
                    tx.set_visible(True)
                else:
                    ln.set_visible(False)
                    tx.set_visible(False)

            n = len(r["hist_level"])
            t = (np.arange(n) - (n - 1)) * UPDATE_S
            self.ln_lvl.set_data(t, r["hist_level"])
            self.ln_noi.set_data(t, r["hist_noise"])
            self.ln_f0.set_data(t, r["hist_f0"])
            self.canvas.draw_idle()

            if v:
                color = voice_color(v)
                self.lbl_gender.config(text=v.label, fg=color)
                self.lbl_conf.config(text=f"{v.confidence:.0f} % confidence", fg=color)
                phon = v.phonation.upper()
                self.lbl_phon.config(text=(f"{phon} REGISTER" if v.falsetto else f"Phonation: {v.phonation}")
                                     + (f"\n{v.note}" if v.falsetto and v.note else ""),
                                     fg=WARN_C if v.falsetto else "#b7bdd0")
                self.val["f0"].config(text=f"{v.f0:.0f} Hz")
                for i, k in enumerate(("f1", "f2", "f3", "f4")):
                    fv = v.formants[i]
                    self.val[k].config(text="n/a" if fv is None else f"{fv:.0f} Hz")
                self.val["vtl"].config(text="n/a" if v.vtl_cm is None else f"{v.vtl_cm:.1f} cm")
                self.val["h1h2"].config(text="n/a" if v.h1h2 is None else f"{v.h1h2:+.0f} dB")
            else:
                msg = "Analysing voice..." if r["speaking"] else "Waiting for voice..."
                self.lbl_gender.config(text="—", fg="#b7bdd0")
                self.lbl_conf.config(text=msg, fg="#b7bdd0")
                self.lbl_phon.config(text="")
                for k in self.val:
                    self.val[k].config(text="-")
            self.status.set("● Voice detected" if r["speaking"] else "Listening...")

            rating, rcolor = noise_rating(r["noise"])
            self.style.configure("Noise.Horizontal.TProgressbar", background=rcolor)
            self.pb_noise["value"] = float(np.clip((r["noise"] + 90) / 80 * 100, 0, 100))
            self.lbl_noise.config(text=f"{r['noise']:.0f} dBFS  ·  {rating}", fg=rcolor)
            self.pb_level["value"] = float(np.clip((r["level"] + 90) / 80 * 100, 0, 100))
            self.lbl_level.config(text=f"{r['level']:.0f} dBFS")
            self.lbl_snr.config(text=f"SNR: {r['snr']:.0f} dB")

    # ======================================================================
    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title(f"{APP_NAME} {RELEASE} - Noise Reduction & Voice Analysis Studio")
            self.geometry("1260x940")
            self.configure(bg=BG)
            self.minsize(1060, 800)

            self.sr = 44100
            self.noisy = None
            self.clean = None
            self.info = None
            self.src_name = ""
            self.recording = False
            self.rec_chunks = []
            self.rec_stream = None
            self.rec_t0 = 0.0
            self.rec_peak = 0.0
            self.play_t0 = None
            self.play_dur = 0.0
            self.q = queue.Queue()
            self.playheads = []

            self._style()
            self._build_header()
            self._build_footer()
            self.nb = ttk.Notebook(self)
            self.nb.pack(fill="both", expand=True, padx=8, pady=(2, 4))
            self.tab1 = ttk.Frame(self.nb)
            self.nb.add(self.tab1, text="  Noise Reduction Studio  ")
            self.live = LiveTab(self.nb)
            self.nb.add(self.live, text="  Live Voice Analyzer  ")
            self._build_controls()
            self._build_plots()
            self._build_menu()
            self.nb.bind("<<NotebookTabChanged>>", self._on_tab)
            self.protocol("WM_DELETE_WINDOW", self._on_close)
            self.after(50, self._poll)

        # ---- layout --------------------------------------------------------
        def _style(self):
            s = ttk.Style(self)
            s.theme_use("clam")
            s.configure("TFrame", background=BG)
            s.configure("Panel.TFrame", background=PANEL)
            s.configure("TLabel", background=BG, foreground=FG, font=("Segoe UI", 10))
            s.configure("Panel.TLabel", background=PANEL, foreground=FG)
            s.configure("TButton", background="#2a2f3d", foreground=FG,
                        font=("Segoe UI", 10, "bold"), padding=(12, 7), borderwidth=0)
            s.map("TButton", background=[("active", "#38405a"), ("disabled", "#20232d")],
                  foreground=[("disabled", "#666")])
            s.configure("Accent.TButton", background=ACCENT, foreground="#05110f")
            s.map("Accent.TButton", background=[("active", "#27e6c8"), ("disabled", "#20413c")])
            s.configure("Rec.TButton", background=RED, foreground="white")
            s.map("Rec.TButton", background=[("active", "#ff7380"), ("disabled", "#4a2328")])
            s.configure("Horizontal.TProgressbar", troughcolor="#2a2f3d",
                        background=ACCENT, thickness=14, borderwidth=0)
            s.configure("TScale", background=PANEL)
            s.configure("TNotebook", background=BG, borderwidth=0)
            s.configure("TNotebook.Tab", background="#20232d", foreground=FG,
                        font=("Segoe UI", 10, "bold"), padding=(18, 8), borderwidth=0)
            s.map("TNotebook.Tab", background=[("selected", ACCENT)],
                  foreground=[("selected", "#05110f")])
            s.configure("TCombobox", fieldbackground="#2a2f3d", background="#2a2f3d",
                        foreground=FG, arrowcolor=FG)
            s.map("TCombobox", fieldbackground=[("readonly", "#2a2f3d")],
                  foreground=[("readonly", FG)])
            self.option_add("*TCombobox*Listbox.background", "#2a2f3d")
            self.option_add("*TCombobox*Listbox.foreground", FG)

        def _build_header(self):
            h = ttk.Frame(self)
            h.pack(fill="x", padx=18, pady=(14, 4))
            tk.Label(h, text="VoiceClean", bg=BG, fg=ACCENT,
                     font=("Segoe UI", 22, "bold")).pack(side="left")
            tk.Label(h, text=" ALPHA", bg=BG, fg=WARN_C,
                     font=("Segoe UI", 12, "bold")).pack(side="left", pady=(10, 0))
            tk.Label(h, text="   Noise Reduction & Voice Analysis Studio", bg=BG, fg=FG,
                     font=("Segoe UI", 12)).pack(side="left", pady=(8, 0))
            tk.Label(h, text=f"{RELEASE}  ·  by {AUTHOR}  ·  {LOCATION}", bg=BG, fg="#8a91a5",
                     font=("Segoe UI", 10, "italic")).pack(side="right", pady=(10, 0))

        def _build_menu(self):
            m = tk.Menu(self)
            fm = tk.Menu(m, tearoff=0)
            fm.add_command(label="Open audio...        Ctrl+O", command=self.open_file)
            fm.add_command(label="Record / Stop        Ctrl+R", command=self.toggle_record)
            fm.add_separator()
            fm.add_command(label="Save clean audio...  Ctrl+S", command=self.save_clean)
            fm.add_command(label="Export analysis report (JSON)...", command=self.export_report)
            fm.add_command(label="Export figure (PNG)...", command=self.export_figure)
            fm.add_separator()
            fm.add_command(label="Quit", command=self._on_close)
            m.add_cascade(label="File", menu=fm)
            pm = tk.Menu(m, tearoff=0)
            pm.add_command(label="Remove noise         Ctrl+Enter", command=self.start_processing)
            m.add_cascade(label="Process", menu=pm)
            hm = tk.Menu(m, tearoff=0)
            hm.add_command(label="About", command=self._about)
            m.add_cascade(label="Help", menu=hm)
            self.config(menu=m)
            self.bind("<Control-o>", lambda e: self.open_file())
            self.bind("<Control-r>", lambda e: self.toggle_record())
            self.bind("<Control-s>", lambda e: self.save_clean())
            self.bind("<Control-Return>", lambda e: self.start_processing())

        def _about(self):
            messagebox.showinfo(
                f"About {APP_NAME}",
                f"{APP_NAME} {RELEASE}\nby {AUTHOR}\n{LOCATION}, {YEAR}\n\n"
                "Denoiser: STFT + minimum-statistics noise tracking +\n"
                "decision-directed Wiener / MMSE-LSA gain.\n\n"
                "Voice analyser: YIN pitch, pitch-independent LPC formants,\n"
                "vocal-tract length estimation and falsetto detection.")

        def _build_controls(self):
            p = ttk.Frame(self.tab1, style="Panel.TFrame")
            p.pack(fill="x", padx=18, pady=6)
            row = ttk.Frame(p, style="Panel.TFrame")
            row.pack(fill="x", padx=12, pady=(10, 4))

            self.btn_rec = ttk.Button(row, text="● Record", style="Rec.TButton", command=self.toggle_record)
            self.btn_rec.pack(side="left", padx=(0, 6))
            ttk.Button(row, text="Open audio file...", command=self.open_file).pack(side="left", padx=6)
            self.btn_proc = ttk.Button(row, text="Remove noise", style="Accent.TButton",
                                       command=self.start_processing, state="disabled")
            self.btn_proc.pack(side="left", padx=6)
            self.btn_save = ttk.Button(row, text="Save clean audio", command=self.save_clean, state="disabled")
            self.btn_save.pack(side="left", padx=6)

            tk.Label(row, text="Strength", bg=PANEL, fg=FG).pack(side="left", padx=(22, 4))
            self.strength = tk.DoubleVar(value=1.0)
            self.lbl_strength = tk.Label(row, text="1.0", bg=PANEL, fg=ACCENT, width=4,
                                         font=("Consolas", 10, "bold"))
            ttk.Scale(row, from_=0.5, to=2.0, variable=self.strength, length=130,
                      command=lambda v: self.lbl_strength.config(text=f"{float(v):.1f}")).pack(side="left")
            self.lbl_strength.pack(side="left")
            tk.Label(row, text="Algorithm", bg=PANEL, fg=FG).pack(side="left", padx=(14, 4))
            self.method = tk.StringVar(value="OM-LSA (most noise removed)")
            ttk.Combobox(row, state="readonly", width=24, textvariable=self.method,
                         values=["OM-LSA (most noise removed)", "MMSE-LSA (smoothest, least musical noise)", "Wiener (decision-directed)"]).pack(side="left")

            row2 = ttk.Frame(p, style="Panel.TFrame")
            row2.pack(fill="x", padx=12, pady=(2, 8))
            self.btn_po = ttk.Button(row2, text="▶ Play original", command=lambda: self.play("noisy"), state="disabled")
            self.btn_po.pack(side="left", padx=(0, 6))
            self.btn_pc = ttk.Button(row2, text="▶ Play clean", command=lambda: self.play("clean"), state="disabled")
            self.btn_pc.pack(side="left", padx=6)
            self.btn_pn = ttk.Button(row2, text="▶ Play noise only", command=lambda: self.play("noise"), state="disabled")
            self.btn_pn.pack(side="left", padx=6)
            self.btn_stop = ttk.Button(row2, text="■ Stop", command=self.stop, state="disabled")
            self.btn_stop.pack(side="left", padx=6)

            chk = dict(bg=PANEL, fg=FG, selectcolor=PANEL, activebackground=PANEL, activeforeground=FG)
            self.match_loud = tk.BooleanVar(value=True)
            tk.Checkbutton(row2, text="Match loudness (A/B)", variable=self.match_loud, **chk).pack(
                side="left", padx=(10, 2))
            self.show_label = tk.BooleanVar(value=True)
            tk.Checkbutton(row2, text="Male/female label (experimental)", variable=self.show_label,
                           **chk).pack(side="left", padx=2)
            self.norm_save = tk.BooleanVar(value=False)
            tk.Checkbutton(row2, text="Save at -16 LUFS", variable=self.norm_save, **chk).pack(
                side="left", padx=2)

            self.status = tk.StringVar(value="Ready. Record or open a noisy audio file.")
            tk.Label(row2, textvariable=self.status, bg=PANEL, fg="#b7bdd0",
                     font=("Segoe UI", 10)).pack(side="left", padx=18)

            self.pbar = ttk.Progressbar(p, mode="determinate", maximum=100)
            self.pbar.pack(fill="x", padx=12, pady=(0, 6))
            self.voice_var = tk.StringVar(value="Voice analysis: -")
            self.voice_lbl = tk.Label(p, textvariable=self.voice_var, bg=PANEL, fg="#b7bdd0",
                                      font=("Segoe UI", 11, "bold"), anchor="w")
            self.voice_lbl.pack(fill="x", padx=12, pady=(0, 2))
            self.note_var = tk.StringVar(value="")
            tk.Label(p, textvariable=self.note_var, bg=PANEL, fg=WARN_C,
                     font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=12)
            self.metrics_var = tk.StringVar(value="Metrics: -")
            tk.Label(p, textvariable=self.metrics_var, bg=PANEL, fg="#9aa1b5",
                     font=("Consolas", 9), anchor="w").pack(fill="x", padx=12, pady=(2, 10))

        def _build_plots(self):
            self.fig = Figure(figsize=(11, 6.6), facecolor=BG)
            gs = self.fig.add_gridspec(3, 2, width_ratios=[2.2, 1], height_ratios=[0.8, 1.6, 1.6],
                                       hspace=0.46, wspace=0.18,
                                       left=0.07, right=0.98, top=0.95, bottom=0.08)
            self.ax_w = self.fig.add_subplot(gs[0, 0])
            self.ax1 = self.fig.add_subplot(gs[1, 0])
            self.ax2 = self.fig.add_subplot(gs[2, 0])
            self.ax3 = self.fig.add_subplot(gs[1:, 1])
            self._reset_axes()
            self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab1)
            self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=18, pady=4)

        def _build_footer(self):
            tk.Label(self, text=f"© {YEAR} {AUTHOR}, {LOCATION}  |  DSP: STFT + OM-LSA / MMSE-LSA / Wiener denoising  |  "
                                "YIN pitch · cepstrally-smoothed LPC formants · vocal-tract-length gender estimation",
                     bg=BG, fg="#6c7388", font=("Segoe UI", 9)).pack(side="bottom", pady=(0, 8))

        def _style_ax(self, ax, title, xl="", yl=""):
            ax.clear()
            ax.set_facecolor("#0c0e13")
            ax.set_title(title, color=FG, fontsize=10, loc="left", fontweight="bold")
            ax.set_xlabel(xl, color="#9aa1b5", fontsize=9)
            ax.set_ylabel(yl, color="#9aa1b5", fontsize=9)
            ax.tick_params(colors="#9aa1b5", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#2a2f3d")

        def _reset_axes(self):
            self._style_ax(self.ax_w, "WAVEFORM  (orange = original, teal = clean)", "", "Amp")
            self._style_ax(self.ax1, "ORIGINAL SPECTROGRAM  (noise highlighted in red)", "", "Frequency (Hz)")
            self._style_ax(self.ax2, "CLEAN SPECTROGRAM", "Time (s)", "Frequency (Hz)")
            self._style_ax(self.ax3, "AVERAGE SPECTRUM & NOISE PROFILE", "Level (dB)", "Frequency (Hz)")
            self.playheads = []

        # ---- tabs / lifecycle ----------------------------------------------
        def _on_tab(self, _event=None):
            on_live = self.nb.index(self.nb.select()) == 1
            if on_live:
                if hasattr(self, "btn_stop"):
                    self.stop()                # stop any playback of the studio tab
            else:
                self.live.stop()               # release the microphone

        def _on_close(self):
            try:
                self.live.stop()
                if self.recording and self.rec_stream is not None:
                    self.rec_stream.stop()
                    self.rec_stream.close()
                self.stop()
            finally:
                self.destroy()

        # ---- audio input ---------------------------------------------------
        def open_file(self):
            if sf is None:
                return messagebox.showerror("Error", "soundfile is not available.")
            path = filedialog.askopenfilename(
                title="Open audio",
                filetypes=[("Audio", "*.wav *.flac *.ogg *.oga *.mp3 *.aiff *.aif *.m4a *.aac *.opus *.wma *.mp4 *.webm"),
                           ("All", "*.*")])
            if not path:
                return
            try:
                x, sr = read_audio(path)
            except Exception as e:
                LOG.exception("could not read %s", path)
                return messagebox.showerror("Error", f"Could not read file:\n{e}")
            self.src_name = Path(path).name
            self._set_noisy(x, sr, f"Loaded: {self.src_name}")

        def toggle_record(self):
            if sd is None:
                return messagebox.showerror("Error", "sounddevice / audio backend not available.")
            if not self.recording:
                self.rec_chunks = []
                self.rec_peak = 0.0

                def cb(d, *_):
                    self.rec_chunks.append(d.copy())
                    self.rec_peak = float(np.max(np.abs(d)))

                try:
                    self.rec_stream = sd.InputStream(samplerate=44100, channels=1, dtype="float32", callback=cb)
                    self.rec_stream.start()
                except Exception as e:
                    LOG.exception("recording error")
                    return messagebox.showerror("Microphone error", str(e))
                self.recording = True
                self.rec_t0 = time.time()
                self.btn_rec.config(text="■ Stop recording")
                self._tick_rec()
            else:
                self.rec_stream.stop()
                self.rec_stream.close()
                self.recording = False
                self.btn_rec.config(text="● Record")
                if self.rec_chunks:
                    self.src_name = "recording"
                    self._set_noisy(np.concatenate(self.rec_chunks)[:, 0], 44100, "Recording captured.")

        def _tick_rec(self):
            if self.recording:
                db = 20 * np.log10(self.rec_peak + 1e-9)
                warn = "   ⚠ CLIPPING" if self.rec_peak > 0.98 else ""
                self.status.set(f"Recording...  {time.time() - self.rec_t0:5.1f} s   peak {db:5.1f} dBFS{warn}")
                self.after(100, self._tick_rec)

        def _set_noisy(self, x, sr, msg):
            self.stop()
            self.noisy, self.sr, self.clean, self.info = x, sr, None, None
            self.status.set(f"{msg}  ({len(x) / sr:.1f} s, {sr} Hz)")
            self.pbar["value"] = 0
            self.btn_proc.config(state="normal")
            self.btn_po.config(state="normal")
            self.btn_pc.config(state="disabled")
            self.btn_pn.config(state="disabled")
            self.btn_save.config(state="disabled")
            self.voice_var.set("Voice analysis: -")
            self.voice_lbl.config(fg="#b7bdd0")
            self.note_var.set("")
            self.metrics_var.set("Metrics: -")
            self._reset_axes()
            self._draw_wave(self.noisy, None)
            f, t, S = spectrogram_db(self.noisy, self.sr)
            self._draw_spec(self.ax1, f, t, S, "ORIGINAL SPECTROGRAM  (noise highlighted in red)")
            self.ax2.text(0.5, 0.5, "Press  'Remove noise'", color="#6c7388", ha="center",
                          va="center", transform=self.ax2.transAxes)
            self.canvas.draw_idle()

        # ---- processing ----------------------------------------------------
        def start_processing(self):
            if self.noisy is None or str(self.btn_proc["state"]) == "disabled":
                return
            self.btn_proc.config(state="disabled")
            x, sr, st = self.noisy.copy(), self.sr, float(self.strength.get())
            choice = self.method.get()
            method = "omlsa" if choice.startswith("OM") else "lsa" if choice.startswith("MMSE") else "wiener"
            classify = bool(self.show_label.get())

            def work():
                try:
                    y, info = denoise(x, sr, st, method,
                                      lambda p, m="": self.q.put(("p", p * 0.93, m)))
                    self.q.put(("p", 95, "Analysing voice (pitch + formants)..."))
                    try:
                        info["voice"] = pick_best(analyze_voice(x, sr, classify=classify),
                                                  analyze_voice(y, sr, classify=classify))
                    except Exception:
                        LOG.exception("voice analysis failed")
                        info["voice"] = None
                    self.q.put(("done", y, info))
                except Exception as e:
                    LOG.exception("processing failed")
                    self.q.put(("err", str(e)))
            threading.Thread(target=work, daemon=True).start()

        def _poll(self):
            try:
                while True:
                    m = self.q.get_nowait()
                    if m[0] == "p":
                        self.pbar["value"] = m[1]
                        if m[2]:
                            self.status.set(f"{m[2]}  {int(m[1])} %")
                    elif m[0] == "done":
                        self._show_result(m[1], m[2])
                    elif m[0] == "err":
                        self.btn_proc.config(state="normal")
                        messagebox.showerror("Processing error", m[1])
            except queue.Empty:
                pass
            self._update_playhead()
            self.after(50, self._poll)

        def _draw_wave(self, noisy, clean):
            ax = self.ax_w
            self._style_ax(ax, "WAVEFORM  (orange = original, teal = clean)", "", "Amp")
            tn, en = waveform_envelope(noisy)
            ax.fill_between(tn / self.sr, -en, en, color="#ff9f43", alpha=0.65, lw=0)
            if clean is not None:
                tc, ec = waveform_envelope(clean)
                ax.fill_between(tc / self.sr, -ec, ec, color=ACCENT, alpha=0.75, lw=0)
            ax.set_xlim(0, len(noisy) / self.sr)
            ax.set_ylim(-1.02, 1.02)
            ph = ax.axvline(0, color="white", lw=1.2, visible=False)
            self.playheads.append(ph)

        def _draw_spec(self, ax, f, t, S, title, mask=None):
            self._style_ax(ax, title, "Time (s)" if ax is self.ax2 else "", "Frequency (Hz)")
            vmax = np.percentile(S, 99.5)
            ext = [t[0], t[-1], f[0], f[-1]]
            ax.imshow(S, origin="lower", aspect="auto", extent=ext, cmap="magma",
                      vmin=vmax - 80, vmax=vmax)
            if mask is not None:
                ax.imshow(np.ma.masked_where(~mask, np.ones_like(S)), origin="lower", aspect="auto",
                          extent=ext, cmap=ListedColormap([RED]), alpha=0.38, vmin=0, vmax=1)
            ax.set_ylim(0, min(MAX_FREQ_VIEW, self.sr / 2))
            ph = ax.axvline(0, color=ACCENT, lw=1.3, visible=False)
            self.playheads.append(ph)

        def _show_result(self, y, info):
            self.clean, self.info = y, info
            self.pbar["value"] = 100
            self.status.set("Noise removed. Compare both versions with the play buttons.")
            self._reset_axes()
            self._draw_wave(self.noisy, self.clean)
            f, t, S1 = spectrogram_db(self.noisy, self.sr)
            _, _, S2 = spectrogram_db(self.clean, self.sr)
            mask = info["mask"] if info.get("mask") is not None and info["mask"].shape == S1.shape else None
            self._draw_spec(self.ax1, f, t, S1, "ORIGINAL SPECTROGRAM  (noise highlighted in red)", mask)
            self._draw_spec(self.ax2, f, t, S2, "CLEAN SPECTROGRAM")
            self._show_voice(info.get("voice"), t)
            self.metrics_var.set("Metrics: " + format_metrics(info["metrics"]))

            fr = info["freqs"]
            db = lambda p: 10 * np.log10(p + 1e-12)
            m_clean = (10 ** (S2 / 20)) ** 2
            self.ax3.plot(db(info["mean_pw"]), fr, color="#ff9f43", lw=1, label="Original")
            self.ax3.plot(db(m_clean.mean(axis=1)), fr, color=ACCENT, lw=1, label="Clean")
            self.ax3.plot(db(info["noise_pw"]), fr, color=RED, lw=1.6, label="Noise floor")
            self.ax3.fill_betweenx(fr, db(info["noise_pw"]), db(info["noise_pw"]).min() - 5,
                                   color=RED, alpha=0.18)
            self.ax3.set_ylim(0, min(MAX_FREQ_VIEW, self.sr / 2))
            self.ax3.grid(color="#2a2f3d", lw=0.5)
            style_legend(self.ax3.legend(facecolor="#12141a", edgecolor="#2a2f3d", fontsize=8))
            self.canvas.draw_idle()
            self.btn_proc.config(state="normal")
            self.btn_pc.config(state="normal")
            self.btn_pn.config(state="normal")
            self.btn_save.config(state="normal")

        def _show_voice(self, v, t):
            self.voice_var.set(format_voice(v))
            self.voice_lbl.config(fg=voice_color(v))
            self.note_var.set(("ℹ " + v.note) if (v and v.note) else "")
            if v is None:
                return
            for i, val in enumerate(v.formants):
                if val is None:
                    continue
                self.ax2.axhline(val, color="#7df9ff", lw=0.9, ls="--", alpha=0.75)
                self.ax2.text(t[-1], val, f" F{i + 1}", color="#7df9ff", fontsize=8,
                              va="bottom", ha="right")

        # ---- playback ------------------------------------------------------
        def play(self, which):
            if sd is None:
                return messagebox.showerror("Error", "Audio output backend not available.")
            if which == "noise":
                data = self.info["noise"] if self.info else None
            else:
                data = self.noisy if which == "noisy" else self.clean
            if data is None:
                return
            if which == "clean" and self.match_loud.get() and self.noisy is not None:
                # fair A/B: bring the clean version to the loudness of the original (never clip)
                data = limit_peak(np.asarray(data) * match_loudness(self.noisy, data, self.sr), self.sr, -1.0)
            self.stop()
            try:
                sd.play(data, self.sr)
            except Exception as e:
                LOG.exception("playback error")
                return messagebox.showerror("Playback error", str(e))
            self.play_t0, self.play_dur = time.time(), len(data) / self.sr
            self.btn_stop.config(state="normal")

        def stop(self):
            if sd is not None:
                try:
                    sd.stop()
                except Exception:
                    pass
            self.play_t0 = None
            for ph in self.playheads:
                ph.set_visible(False)
            self.btn_stop.config(state="disabled")
            if hasattr(self, "canvas"):
                self.canvas.draw_idle()

        def _update_playhead(self):
            if self.play_t0 is None:
                return
            t = time.time() - self.play_t0
            if t > self.play_dur:
                return self.stop()
            for ph in self.playheads:
                ph.set_xdata([t, t])
                ph.set_visible(True)
            self.canvas.draw_idle()

        # ---- export --------------------------------------------------------
        def save_clean(self):
            if self.clean is None:
                return
            types = [("WAV 24-bit", "*.wav")] + ([("FLAC 24-bit", "*.flac")] if sf is not None else [])
            path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile="clean_voice.wav",
                                                filetypes=types)
            if path:
                try:
                    out = self.clean
                    if self.norm_save.get():
                        out, _ = normalize_loudness(out, self.sr, -16.0, -1.0)
                    write_audio(path, out, self.sr)
                    self.status.set(f"Saved: {path}")
                except Exception as e:
                    LOG.exception("save failed")
                    messagebox.showerror("Save error", str(e))

        def export_report(self):
            if self.info is None:
                return messagebox.showinfo("Report", "Process an audio file first.")
            path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="voiceclean_report.json",
                                                filetypes=[("JSON", "*.json")])
            if not path:
                return
            v = self.info.get("voice")
            report = {"app": APP_NAME, "version": __version__, "source": self.src_name,
                      "sample_rate": self.sr, "duration_s": len(self.noisy) / self.sr,
                      "denoise": self.info["metrics"], "voice": v.to_dict() if v else None,
                      "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
            Path(path).write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
            self.status.set(f"Report saved: {path}")

        def export_figure(self):
            path = filedialog.asksaveasfilename(defaultextension=".png", initialfile="voiceclean_analysis.png",
                                                filetypes=[("PNG", "*.png")])
            if path:
                self.fig.savefig(path, dpi=170, facecolor=BG)
                self.status.set(f"Figure saved: {path}")

    App().mainloop()
