import json
import os
import time
import urllib.request
import tkinter as tk
from logging import config
from tkinter import messagebox, ttk
import cv2
import mediapipe as mp
from fontTools.misc.symfont import last
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageTk

from ml_utils import (
    add_samples_and_train,
    delete_sign,
    extract_two_hand_features,
    list_trained_signs,
    load_classifier,
)
from paths import data_path, resource_path
from voice import OfflineSpeaker, save_translation

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
SAMPLES_PER_SIGN = 40

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

def ensure_model():
    bundled = resource_path("hand_landmarker.task")
    if os.path.exists(bundled):
        return bundled
    local = data_path("hand_landmarker.task")
    if not os.path.exists(local):
        print("Downloading hand_landmarker.task (one-time setup)...")
        urllib.request.urlretrieve(MODEL_URL, local)
    return local

def draw_hand(frame, landmarks):
    h, w, = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 220, 120), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)

def classify_rules(lm):
    index_up = lm[8].y < lm[6].y
    middle_up = lm[2].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_up = lm[20].y < lm[18].y
    fingers = [index_up, middle_up, ring_up, pinky_up]

    if fingers == [True, True, True, True]:
        return "HELLO"
    if fingers == [True, True, False, False]:
        return "THANKS YOU"
    if fingers == [True, False, False, False]:
        return "HELP"
    if fingers == [False, False, False, False]:
        if lm[4].y < lm[3].y and lm[4].y < lm[5].y:
            return "YES"
        return "STOP"
    return None

class SignTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Offline Sign Language Translator")
        self.root.configure(bg="#18181b")
        icon_file = resource_path("app.ico")
        if os.path.exists(icon_file):
            try:
                self.root.iconbitmap(icon_file)
            except Exception:
                pass

        self.speaker = OfflineSpeaker()
        self.config_file = data_path("config.json")
        cfg = self._load_config()
        self.current_lang = cfg.get("lang", "en")
        self.hold_seconds = tk.DoubleVar(value=cfg.get("hold_seconds", 0.8))
        self.auto_speak = tk.BooleanVar(value=cfg.get("auto_speak", True))
        self.sentence_signs = []

        # Live detection state
        self.candidate_sign = None
        self.candidate_start = 0.0
        self.last_added_sign = None
        self.last_ts = 0

        # In-app training state
        self.mode = "LIVE"  # "LIVE", "COUNTDOWN", or "RECORDING"
        self.train_sign_name = ""
        self.train_start_time = 0.0
        self.train_samples = []

        # Load MediaPipe HandLandmarker with 2-hand support
        model_path = ensure_model()
        with open(model_path, "rb") as f:
            model_bytes = f.read()
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.custom_clf = load_classifier()

        self._build_ui()
        self.cap = cv2.VideoCapture(0)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_frame()

        def _load_config(self):
            if os.path.exists(self.config_file):
                with open(self.config_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            return {}

        def _save_config(self):
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "lang": self.current_lang,
                        "hold_seconds": round(self.hold_seconds.get(), 2),
                        "auto_speak": self.auto_speak.get(),
                    },
                    f,
                    indent=2,
                )

        def _build_ui(self):
            top = tk.Frame(self.root, bg="#18181b", pady=8)
            top.pack(fill="x", padx=12)

            self.lang_buttons = {}
            for code, label in [("en", "English"), ("hi", "हिन्दी (Hindi)"), ("kn", "ಕನ್ನಡ (Kannada)")]:
                btn = tk.Button(
                    top,
                    text=label,
                    font=("Segoe UI", 11, "bold"),
                    padx=12,
                    pady=6,
                    relief="flat",
                    command=lambda c=code: self.set_language(c),
                )
                btn.pack(side="left", padx=4)
                self.lang_buttons[code] = btn

            tk.Button(
                top, text="Manage Signs",
                bg = "#3f3f46",
                fg="#ffffff",
                font=("Segoe UI", 10),
                padx=10,
                pady=6,
                relief="flat",
                command=self.open_sign_manager,
            ).pack(side="right", padx=4)

            tk.Checkbutton(
                top,
                text="Auto-Speak",
                variable=self.auto_speak,
                bg="#18181b",
                fg="#e4e4e7",
                selectcolor="#27272a",
                activebackground="#18181b",
                activeforeground="#ffffff",
                font=("Segoe UI", 10),
            ).pack(side="right", padx=8)

            self.video_label = tk.Label(self.root, bg="#09090b")
            self.video_label.pack(padx=12, pady=4)

            self.progress = ttk.Progressbar(self.root, orient="horizontal", length=640, mode="determinate")
            self.progress.pack(padx=12, pady=(2, 6))

            speed_bar = tk.Frame(self.root, bg="#18181b")
            speed_bar.pack(fill="x", padx=16, pady=(0, 4))
            tk.Label(speed_bar, text="Hold Speed (sec):", bg="#18181b", fg="#a1a1aa", font=("Segoe UI", 9)
                     ).pack(side="left")
            tk.Scale(
                speed_bar,
                from_=0.3,
                to=2.0,
                resolution=0.1,
                orient="horizontal",
                variable=self.hold_seconds,
                bg="#18181b",
                fg="#e4e4e7",
                highlightthickness=0,
                troughcolor="#27272a",
                length=180,
            ).pack(side="left", padx=8)

            self.sign_label = tk.Label(
                self.root,
                text="Show a sign...",
                font=("Segoe UI", 24, "bold"),
                bg="#18181b",
                fg="#34d399",
            )
            self.sign_label.pack(pady=4)

            sentence_frame = tk.Frame(self.root, bg="#27272a", padx=12, pady=10)
            sentence_frame.pack(fill="x", padx=12, pady=8)

            tk.Label(
                sentence_frame, text="Sentence:", font=("Segoe UI", 10, "bold"),
                bg="#27272a", fg="#a1a1aa",
            ).pack(anchor="w")

            self.sentence_label = tk.Label(
                sentence_frame, text="(hold signs to build a sentence)",
                font=("Segoe UI", 16), bg="#27272a", fg="#ffffff",
                wraplength=600, justify="left",
            )
            self.sentence_label.pack(anchor="w", pady=(4, 8))

            controls = tk.Frame(sentence_frame, bg="#27272a")
            controls.pack(fill="x")

            tk.Button(
            controls, text = "Speak Sentence", bg = "#10b981", fg = "#ffffff",
            font = ("Segoe UI", 10, "bold"), relief = "flat", padx = 14, pady = 6,
            command = self.speak_sentence,
            ).pack(side="left", padx=(0, 6))

            tk.Button(
                controls, text="Undo", bg="#3f3f46", fg="#ffffff",
                font=("Segoe UI", 10), relief="flat", padx=12, pady=6,
                command=self.undo_word,
            ).pack(side="left", padx=4)

            tk.Button(
                controls, text="Clear", bg="#ef4444", fg="#ffffff",
                font=("Segoe UI", 10), relief="flat", padx=12, pady=6,
                command=self.clear_sentence,
            ).pack(side="left", padx=4)

            self.set_language(self.current_lang)

            def open_train_dialog(self):
                dialog = tk.Toplevel(self.root)
                dialog.title("Train New Sign")
                dialog.configure(bg="#18181b", padx=16, pady=16)
                dialog.grab_set()

                fields = [
                    ("Sign Name (e.g. NAMASTE):", "sign"),
                    ("English Phrase:", "en"),
                    ("Hindi (Devanagari, optional):", "hi"),
                    ("Kannada (Kannada script, optional):", "kn"),
                ]
                entries = {}
                for i, (label, key) in enumerate(fields):
                    tk.Label(dialog, text=label, bg="#18181b", fg="#e4e4e7", font=("Segoe UI", 10)).grid(
                        row=i, column=0, sticky="w", pady=4
                    )
                    entry = tk.Entry(dialog, width=28, font=("Segoe UI", 11))
                    entry.grid(row=i, column=1, padx=(10, 0), pady=4)
                    entries[key] = entry

                    def start_recording():
                        sign = entries["sign"].get().strip().upper()
                        if not sign:
                            messagebox.showwarning("Missing Name", "Please enter a sign name.", parent=dialog)
                            return
                        en_text = entries["en"].get().strip() or sign.title()
                        hi_text = entries["hi"].get().strip()
                        kn_text = entries["kn"].get().strip()

                        save_translation(sign, en_text, hi_text, kn_text)
                        self.speaker.reload()

                        self.train_sign_name = sign
                        self.train_samples = []
                        self.train_start_time = time.time()
                        self.mode = "COUNTDOWN"
                        dialog.destroy()

                    tk.Button(
                        dialog, text="Start Recording (2s Countdown)", bg="#3b82f6", fg="#ffffff",
                        font=("Segoe UI", 10, "bold"), relief="flat", padx=14, pady=8,
                        command=start_recording,
                    ).grid(row=len(fields), column=0, columnspan=2, pady=(12, 0))

                def open_sign_manager(self):
                    win = tk.Toplevel(self.root)
                    win.title("Manage Trained Signs")
                    win.configure(bg="#18181b", padx=16, pady=16)
                    win.grab_set()

                    list_frame = tk.Frame(win, bg="#18181b")
                    list_frame.pack(fill="both", expand=True)

                    def refresh():
                        for widget in list_frame.winfo_children():
                            widget.destroy()
                        signs = list_trained_signs()
                        if not signs:
                            tk.Label(
                                list_frame,
                                text="No custom signs trained yet.\nClick '+ Train Sign' to add some!",
                                bg="#18181b",
                                fg="#a1a1aa",
                                font=("Segoe UI", 10),
                                pady=12,
                            ).pack()
                            return

                        for name, count in sorted(signs.items()):
                            row = tk.Frame(list_frame, bg="#27272a", padx=10, pady=6)
                            row.pack(fill="x", pady=3)
                            tk.Label(
                                row,
                                text=f"{name}  ({count} samples)",
                                bg="#27272a",
                                fg="#ffffff",
                                font=("Segoe UI", 11),
                            ).pack(side="left")
                            tk.Button(
                                row,
                                text="Delete",
                                bg="#ef4444",
                                fg="#ffffff",
                                font=("Segoe UI", 9, "bold"),
                                relief="flat",
                                padx=10,
                                pady=3,
                                command=lambda s=name: remove(s),
                            ).pack(side="right")

                    def remove(sign_name):
                        self.custom_clf = delete_sign(sign_name)
                        refresh()
                    refresh()

                def set_language(self, lang):
                    self.current_lang = lang
                    for code, btn in self.lang_buttons.items():
                        btn.configure(
                            bg="#10b981" if code == lang else "#27272a",
                            fg="#ffffff" if code == lang else "#d4d4d8",
                        )
                    self.refresh_sentence_display()

                    def refresh_sentence_display(self):
                        if not self.sentence_signs:
                            self.sentence_label.configure(text="(hold signs to build a sentence)", fg="#71717a")
                            return
                        words = [self.speaker.get_native(s, self.current_lang) for s in self.sentence_signs]
                        self.sentence_label.configure(text=" ".join(words), fg="#ffffff")

                    def speak_sentence(self):
                        if not self.sentence_signs:
                            return
                        words = [self.speaker.get_native(s, self.current_lang) for s in self.sentence_signs]

                        self.speaker.say_text(" ".join(words), self.current_lang)

                        def undo_word(self):
                            if self.sentence_signs:
                                self.sentence_signs.pop()
                                self.refresh_sentence_display()

                        def clear_sentence(self):
                            self.sentence_signs.clear()
                            self.last_added_sign = None
                            self.refresh_sentence_display()

                        def classify_sign(self, result):
                            if self.custom_clf is not None:
                                feats = extract_two_hand_features(result)
                                probs = self.custom_clf.predict_proba([feats])[0]
                                best_idx = probs.argmax()
                                if probs[best_idx] >= 0.75:
                                    return self.custom_clf.classes_[best_idx]
                                return None
                            return classify_rules(result.hand_landmarks[0])

                        def update_frame(self):
                            ok, frame = self.cap.read()
                            if ok:
                                frame = cv2.flip(frame, 1)
                                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                                ts = max(int(time.time() * 1000), self.last_ts + 1)
                                self.last_ts = ts
                                result = self.detector.detect_for_video(mp_image, ts)

                                for hand in result.hand_landmarks:
                                    draw_hand(frame, hand)

                                    now = time.time()

                                    if self.mode == "COUNTDOWN":
                                        remaining = max(0.0, 2.0 - (now - self.train_start_time))
                                        self.sign_label.configure(
                                            text=f"Get ready for '{self.train_sign_name}'... {remaining:.1f}s",
                                            fg="#fbbf24",
                                        )
                                        if remaining <= 0:
                                            self.mode = "RECORDING"

                                        elif self.mode == "RECORDING":
                                            if result.hand_landmarks:
                                                self.train_samples.append(extract_two_hand_features(result))
                                            count = len(self.train_samples)
                                            self.progress["value"] = (count / SAMPLES_PER_SIGN) * 100
                                            self.sign_label.configure(
                                                text=f"Recording '{self.train_sign_name}': {count}/{SAMPLES_PER_SIGN}",
                                                fg="#60a5fa",
                                            )
                                            if count >= SAMPLES_PER_SIGN:
                                                clf, total_signs = add_samples_and_train(self.train_sign_name,
                                                                                         self.train_samples)
                                                if clf is not None:
                                                    self.custom_clf = clf
                                                    self.sign_label.configure(text=f"Trained '{self.train_sign_name}'!",
                                                                              fg="#34d399")
                                                else:
                                                    self.sign_label.configure(
                                                        text=f"Saved! Train 1 more sign to activate AI ({total_signs}/2)",
                                                        fg="#fbbf24",
                                                    )
                                                    self.mode = "LIVE"
                                                    self.progress["value"] = 0
                                            else:
                                                detected_sign = self.classify_sign(
                                                    result) if result.hand_landmarks else Nonehold_sec = self.hold_seconds.get()
                                                if detected_sign:
                                                    native_word = self.speaker.get_native(detected_sign,
                                                                                          self.current_lang)
                                                    self.sign_label.configure(text=native_word, fg="#34d399")

                                                    if detected_sign != self.candidate_sign:
                                                        self.candidate_sign = detected_sign
                                                        self.candidate_start = now

                                                        elapsed = now - self.candidate_start
                                                        self.progress["value"] = min((elapsed / hold_sec) * 100, 100)

                                                        if elapsed >= hold_sec and detected_sign != self.last_added_sign:
                                                            self.sentence_signs.append(detected_sign)
                                                            self.refresh_sentence_display()
                                                            if self.auto_speak.get():
                                                                self.speaker.say(detected_sign, self.current_lang)
                                                                self.last_added_sign = detected_sign
                                                            else:
                                                                self.sign_label.configure(text="Show a sign...",
                                                                                          fg="#34d399")
                                                                self.progress["value"] = 0
                                                                self.candidate_sign = None
                                                                self.last_added_sign = None

                                                                display_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                                                img = ImageTk.PhotoImage(Image.fromarray(display_rgb))
                                                                self.video_label.imgtk = img
                                                                self.video_label.configure(image=img)

                                                                self.root.after(15, self.update_frame)

                                                                def on_close(self):
                                                                    self._save_config()
                                                                    self.cap.release()
                                                                    self.root.destroy()