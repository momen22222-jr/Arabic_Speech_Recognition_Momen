"""Arabic speech recognition GUI (CustomTkinter). Palette and Arabic display from Reem's design.

Layout: left = input (model, microphone, upload, expected command, "run all models"),
right = result (transcription, detected command, confidence, timing, the score of every class) and
a history table of every recognition in this session. Custom classifiers write no text: the window
shows the phrase of the class they picked plus all 7 class probabilities, and "Play back" replays
the audio, so the audience can judge what was heard. All recognition logic lives in app/integration.py, which plugs into
the hooks below and reports back through the display methods. From another thread, wrap display
calls in app.post(fn, *args).

Hooks:  on_start_recording(), on_stop_recording(), on_upload_audio(path), on_model_changed(name),
        on_compare(), on_play()
Display: set_models(names, selected), set_recording(bool), set_processing(bool, message),
         show_result(result, response_ms, expected), show_message(text, level), show_error(text)
"""
from __future__ import annotations

import queue
import sys
import time
import traceback
from tkinter import filedialog, ttk

import customtkinter as ctk

from app.command_detector import COMMAND_PHRASES

APP_TITLE = "Arabic Speech Recognition"
BG, PANEL, PANEL_2, PANEL_3 = "#0f1117", "#181b24", "#222633", "#2b3040"
ACCENT, DANGER, SUCCESS, WARNING = "#6c8cff", "#ff4d5e", "#2ecc8f", "#f5b942"
TEXT, MUTED = "#eef0f6", "#8a90a2"
LEVEL_COLORS = {"info": ACCENT, "success": SUCCESS, "warning": WARNING, "error": DANGER}
NO_EXPECTED = "— not set —"
UNKNOWN_LABEL = "UNKNOWN (not a command)"
CLASSES = [*COMMAND_PHRASES, "UNKNOWN"]
PHRASES = {**{c: ps[0] for c, ps in COMMAND_PHRASES.items()}, "UNKNOWN": "(anything else)"}


def heard_text(result) -> str:
    """What to show as 'heard': the transcription, or for a classifier the phrase of its top class."""
    if result.text or not result.scores:
        return result.text
    top = max(result.scores, key=result.scores.get)
    return "≈ not one of the 6 commands" if top == "UNKNOWN" else f"≈ {PHRASES[top]}"


def _display_text(text: str) -> str:
    """Tk on Windows/macOS shapes right-to-left Arabic itself; Tk 8.6 on Linux needs
    arabic-reshaper + python-bidi (optional) to show it in the right order."""
    if not sys.platform.startswith("linux") or not text:
        return text
    try:
        from bidi.algorithm import get_display
        try:
            import arabic_reshaper
            text = arabic_reshaper.reshape(text)
        except ImportError:
            pass
        return get_display(text)
    except ImportError:
        return text


class SpeechApp(ctk.CTk):
    def __init__(self, commands=("PLAY", "PAUSE", "NEXT", "PREVIOUS", "VOLUME_UP", "VOLUME_DOWN")):
        super().__init__(fg_color=BG)
        ctk.set_appearance_mode("dark")
        self.title(APP_TITLE)
        self.geometry("1180x840")
        self.minsize(980, 720)
        self.on_start_recording = self.on_stop_recording = self.on_upload_audio = None
        self.on_model_changed = self.on_compare = self.on_play = None
        self._queue, self._recording, self._processing, self._rec_started = queue.Queue(), False, False, 0.0
        self._closing = False
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_input(commands)
        self._build_results()
        self._status = ctk.CTkLabel(self, text="", text_color=MUTED, anchor="w")
        self._status.grid(row=2, column=0, columnspan=2, sticky="ew", padx=20, pady=(0, 10))
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._tick)

    # ------------------------------------------------------------------ layout
    def _build_header(self):
        h = ctk.CTkFrame(self, fg_color="transparent")
        h.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(16, 8))
        ctk.CTkLabel(h, text=APP_TITLE, font=ctk.CTkFont(size=26, weight="bold"), text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(h, text="Pretrained ASR (Whisper, Wav2Vec 2.0, HuBERT, XLS-R) and custom voice-command "
                     "classifiers (SVM, HMM, CNN, LSTM) on Arabic speech", text_color=MUTED).pack(anchor="w")

    def _section(self, parent, text):
        ctk.CTkLabel(parent, text=text, text_color=MUTED, font=ctk.CTkFont(size=13)).pack(anchor="w", padx=18, pady=(14, 4))

    def _build_input(self, commands):
        p = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=16, width=330)
        p.grid(row=1, column=0, sticky="nsw", padx=(20, 10), pady=8)
        p.grid_propagate(False)
        self._section(p, "Model")
        self._model_var = ctk.StringVar()
        self._model_menu = ctk.CTkOptionMenu(p, variable=self._model_var, values=["(loading)"], height=36,
                                             fg_color=PANEL_2, button_color=PANEL_3, command=self._model_selected)
        self._model_menu.pack(fill="x", padx=18)
        self._section(p, "Speak")
        self._mic_btn = ctk.CTkButton(p, text="🎙  Start recording", height=64, corner_radius=14,
                                      font=ctk.CTkFont(size=18, weight="bold"), fg_color=ACCENT,
                                      command=self._mic_clicked)
        self._mic_btn.pack(fill="x", padx=18)
        self._rec_label = ctk.CTkLabel(p, text="Press, say a command or a sentence, press again.", text_color=MUTED)
        self._rec_label.pack(anchor="w", padx=18, pady=(6, 0))
        self._upload_btn = ctk.CTkButton(p, text="Upload audio file…", height=36, fg_color=PANEL_2,
                                         hover_color=PANEL_3, command=self._upload_clicked)
        self._upload_btn.pack(fill="x", padx=18, pady=(10, 0))
        self._play_btn = ctk.CTkButton(p, text="▶  Play back the last audio", height=36, fg_color=PANEL_2,
                                       hover_color=PANEL_3, state="disabled",
                                       command=lambda: self.on_play and self._safe(self.on_play))
        self._play_btn.pack(fill="x", padx=18, pady=(10, 0))
        self._section(p, "Expected command (optional, for testing)")
        self._expected_var = ctk.StringVar(value=NO_EXPECTED)
        self._expected_menu = ctk.CTkOptionMenu(p, variable=self._expected_var, height=34, fg_color=PANEL_2,
                                                button_color=PANEL_3,
                                                values=[NO_EXPECTED, *commands, UNKNOWN_LABEL])
        self._expected_menu.pack(fill="x", padx=18)
        self._compare_btn = ctk.CTkButton(p, text="Run all models on the last audio", height=36,
                                          fg_color=PANEL_2, hover_color=PANEL_3, state="disabled",
                                          command=lambda: self.on_compare and self.on_compare())
        self._compare_btn.pack(fill="x", padx=18, pady=(14, 0))
        self._proc_label = ctk.CTkLabel(p, text="", text_color=WARNING)
        self._proc_label.pack(anchor="w", padx=18, pady=(16, 2))
        self._proc_bar = ctk.CTkProgressBar(p, mode="determinate", progress_color=WARNING)
        self._proc_bar.pack(fill="x", padx=18)
        self._proc_bar.set(0)

    def _build_results(self):
        p = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=16)
        p.grid(row=1, column=1, sticky="nsew", padx=(10, 20), pady=8)
        self._section(p, "Recognised text")
        self._text = ctk.CTkTextbox(p, height=80, font=ctk.CTkFont(size=24), fg_color=PANEL_2, wrap="word")
        self._text.pack(fill="x", padx=18)
        self._text._textbox.tag_configure("rtl", justify="right")
        self._text_note = ctk.CTkLabel(p, text="", text_color=MUTED, anchor="w", justify="left")
        self._text_note.pack(fill="x", padx=18)
        row = ctk.CTkFrame(p, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(12, 0))
        self._command = ctk.CTkLabel(row, text="—", width=190, height=40, corner_radius=10, fg_color=PANEL_2,
                                     font=ctk.CTkFont(size=16, weight="bold"), text_color=MUTED)
        self._command.pack(side="left")
        self._conf_bar = ctk.CTkProgressBar(row, width=160)
        self._conf_bar.pack(side="left", padx=(16, 6))
        self._conf_bar.set(0)
        self._conf_label = ctk.CTkLabel(row, text="confidence —", text_color=MUTED)
        self._conf_label.pack(side="left")
        self._time_label = ctk.CTkLabel(row, text="", text_color=MUTED)
        self._time_label.pack(side="right")
        self._scores_title = ctk.CTkLabel(p, text="Score of every class", text_color=MUTED,
                                          font=ctk.CTkFont(size=13))
        self._scores_title.pack(anchor="w", padx=18, pady=(10, 2))
        grid = ctk.CTkFrame(p, fg_color="transparent")
        grid.pack(fill="x", padx=18)
        self._score_rows = {}
        for i, c in enumerate(CLASSES):
            ctk.CTkLabel(grid, text=c, width=110, anchor="w", text_color=TEXT, height=20).grid(row=i, column=0)
            bar = ctk.CTkProgressBar(grid, width=260, height=10, progress_color=PANEL_3)
            bar.grid(row=i, column=1, padx=8)
            bar.set(0)
            pct = ctk.CTkLabel(grid, text="", width=50, anchor="e", text_color=MUTED, height=20)
            pct.grid(row=i, column=2)
            ctk.CTkLabel(grid, text=_display_text(PHRASES[c]), anchor="w", text_color=MUTED,
                         height=20).grid(row=i, column=3, padx=(12, 0), sticky="w")
            self._score_rows[c] = (bar, pct)
        self._section(p, "History (also saved to outputs/realtime/realtime_log.csv)")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("H.Treeview", background=PANEL_2, fieldbackground=PANEL_2, foreground=TEXT,
                        rowheight=28, borderwidth=0, font=("Segoe UI", 11))
        style.configure("H.Treeview.Heading", background=PANEL_3, foreground=TEXT, borderwidth=0)
        cols = ("time", "model", "text", "command", "conf", "ms", "expected", "ok")
        heads = ("Time", "Model", "Recognised text", "Command", "Conf.", "Response ms", "Expected", "✓")
        widths = (70, 190, 240, 100, 60, 95, 100, 30)
        self.history = ttk.Treeview(p, columns=cols, show="headings", style="H.Treeview")
        for c, h, w in zip(cols, heads, widths):
            self.history.heading(c, text=h)
            self.history.column(c, width=w, anchor="e" if c == "text" else "w", stretch=c == "text")
        self.history.tag_configure("ok", foreground=SUCCESS)
        self.history.tag_configure("bad", foreground=DANGER)
        self.history.pack(fill="both", expand=True, padx=18, pady=(0, 18))

    # ------------------------------------------------------------------ events
    def _model_selected(self, name):
        if self.on_model_changed:
            self._safe(self.on_model_changed, name)

    def _mic_clicked(self):
        hook = self.on_stop_recording if self._recording else self.on_start_recording
        if hook and not self._processing:
            self._safe(hook)

    def _upload_clicked(self):
        path = filedialog.askopenfilename(title="Choose an audio file",
                                          filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"), ("All", "*.*")])
        if path and self.on_upload_audio:
            self._safe(self.on_upload_audio, path)

    def _safe(self, fn, *args):
        try:
            fn(*args)
        except Exception as e:  # a bug in a hook must never close the window
            traceback.print_exc()
            self.show_error(f"{type(e).__name__}: {e}")

    def _tick(self):
        if self._closing:
            return
        while True:
            try:
                fn, args = self._queue.get_nowait()
            except queue.Empty:
                break
            self._safe(fn, *args)
        if self._recording:
            self._rec_label.configure(text=f"● Recording… {time.monotonic() - self._rec_started:.1f} s",
                                      text_color=DANGER)
        self.after(50, self._tick)

    def _on_close(self):
        self._closing = True
        self.destroy()

    # ------------------------------------------------------------------ display API
    def post(self, fn, *args):
        """Run fn(*args) on the Tk thread (safe from any thread)."""
        self._queue.put((fn, args))

    @property
    def selected_model(self) -> str:
        return self._model_var.get()

    @property
    def expected_command(self) -> str | None:
        v = self._expected_var.get()
        return None if v == NO_EXPECTED else "UNKNOWN" if v == UNKNOWN_LABEL else v

    def set_models(self, names, selected=None):
        names = list(names) or ["(no models available)"]
        self._model_menu.configure(values=names)
        self._model_var.set(selected if selected in names else names[0])

    def set_recording(self, recording: bool):
        self._recording = recording
        if recording:
            self._rec_started = time.monotonic()
            self._mic_btn.configure(text="■  Stop recording", fg_color=DANGER, hover_color=DANGER)
        else:
            self._mic_btn.configure(text="🎙  Start recording", fg_color=ACCENT, hover_color=ACCENT)
            self._rec_label.configure(text="Press, say a command or a sentence, press again.", text_color=MUTED)
        self._apply_state()

    def set_processing(self, processing: bool, message: str = "Recognising…"):
        self._processing = processing
        self._proc_label.configure(text=message if processing else "")
        if processing:
            self._proc_bar.configure(mode="indeterminate")
            self._proc_bar.start()
        else:
            self._proc_bar.stop()
            self._proc_bar.configure(mode="determinate")  # indeterminate mode leaves a stub drawn
            self._proc_bar.set(0)
        self._apply_state()

    def enable_compare(self, enabled: bool = True):
        """Called once there is a last audio: enables "Run all models" and "Play back"."""
        for b in (self._compare_btn, self._play_btn):
            b.configure(state="normal" if enabled else "disabled")

    def _apply_state(self):
        busy = "disabled" if self._processing else "normal"
        self._mic_btn.configure(state=busy)
        for w in (self._upload_btn, self._model_menu):
            w.configure(state="disabled" if self._processing or self._recording else "normal")

    def show_result(self, result, response_ms: float, expected: str | None = None):
        """Show one recognition (an integration.RecognitionResult) and add it to the history."""
        self._text.configure(state="normal")
        self._text.delete("1.0", "end")
        heard = heard_text(result)
        self._text.insert("1.0", _display_text(heard), "rtl")
        self._text.configure(state="disabled")
        custom = not result.text and bool(result.scores)
        self._text_note.configure(text=(
            "Classifier: it does not write words; it picked the closest of its 7 trained classes "
            "(all 7 probabilities below). Press Play back to hear the audio." if custom else
            "Transcription; the command is found by matching this text with each command's phrases."))
        self._show_scores(result.scores or {}, result.command, custom)
        cmd = result.command or "not understood"
        self._command.configure(text=cmd, fg_color=SUCCESS if result.command else PANEL_3,
                                text_color=BG if result.command else WARNING)
        conf = result.confidence or 0.0
        color = DANGER if conf < 0.5 else WARNING if conf < 0.75 else SUCCESS
        self._conf_bar.configure(progress_color=color)
        self._conf_bar.set(conf)
        self._conf_label.configure(text=f"confidence {conf:.0%}", text_color=color)
        self._time_label.configure(text=f"model {result.inference_time_ms:,.0f} ms · response {response_ms:,.0f} ms")
        ok = "" if expected is None else ("✓" if (result.command or "UNKNOWN") == expected else "✗")
        self.history.insert("", 0, tags=("ok",) if ok == "✓" else ("bad",) if ok == "✗" else (), values=(
            time.strftime("%H:%M:%S"), result.model, _display_text(heard), result.command or "—",
            f"{conf:.0%}", f"{response_ms:,.0f}", expected or "", ok))

    def _show_scores(self, scores, command, custom):
        self._scores_title.configure(text="Probability of each class (sums to 100%)" if custom else
                                     "How well the text matches each command (0-100%)")
        top = max(scores, key=scores.get) if scores else None
        for c, (bar, pct) in self._score_rows.items():
            v = scores.get(c)
            bar.set(v or 0)
            bar.configure(progress_color=(SUCCESS if c == command else WARNING) if c == top else MUTED)
            pct.configure(text="" if v is None else f"{v:.0%}", text_color=TEXT if c == top else MUTED)

    def show_message(self, text: str, level: str = "info"):
        self._status.configure(text=text, text_color=LEVEL_COLORS.get(level, MUTED))

    def show_error(self, text: str):
        self.show_message(text, "error")
