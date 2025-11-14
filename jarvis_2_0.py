#!/usr/bin/env python3
"""
JARVIS 3.0 - single-file Python assistant
Features (default):
 - CLI chatbot loop
 - Optional OpenAI integration (set OPENAI_API_KEY env var)
 - Offline TTS using pyttsx3
 - Optional speech-to-text using SpeechRecognition (with PocketSphinx or Google API)
 - Persistent memory (JSON file)
 - Plugin system (plugins/ folder, each plugin exposes register(jarvis) )
 - Basic command handlers: say, sysinfo, openfile, run, memory, help, exit

Usage:
 1) install deps: pip install -r requirements.txt
    requirements.txt could include:
      pyttsx3
      openai
      SpeechRecognition
      psutil

 2) run: python jarvis_3.0.py

Note: OpenAI integration is optional. If OPENAI_API_KEY is set, JARVIS will use it for more natural replies.
"""

import os
import sys
import json
import time
import threading
import shlex
import subprocess
from pathlib import Path
from datetime import datetime

# Optional imports guarded
try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    import openai
except Exception:
    openai = None

try:
    import psutil
except Exception:
    psutil = None


APP_DIR = Path.home() / ".jarvis3"
APP_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_FILE = APP_DIR / "memory.json"
PLUGINS_DIR = Path.cwd() / "plugins"
PLUGINS_DIR.mkdir(exist_ok=True)

DEFAULT_MEMORY = {
    "conversations": [],
    "notes": {},
}


class Jarvis:
    def __init__(self):
        self.memory = self._load_memory()
        self.tts_engine = None
        if pyttsx3:
            try:
                self.tts_engine = pyttsx3.init()
            except Exception:
                self.tts_engine = None
        self.recognizer = sr.Recognizer() if sr else None
        self.openai_key = os.getenv("OPENAI_API_KEY")
        if openai and self.openai_key:
            openai.api_key = self.openai_key
        self.running = True
        self.load_plugins()

    # ---------- Memory ----------
    def _load_memory(self):
        if MEMORY_FILE.exists():
            try:
                return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            except Exception:
                return DEFAULT_MEMORY.copy()
        else:
            return DEFAULT_MEMORY.copy()

    def save_memory(self):
        try:
            MEMORY_FILE.write_text(json.dumps(self.memory, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            print(f"[jarvis] hibába ütközött a memória mentésekor: {e}")

    # ---------- Speaking ----------
    def speak(self, text, block=False):
        print(f"JARVIS: {text}")
        if self.tts_engine:
            def _s():
                try:
                    self.tts_engine.say(text)
                    self.tts_engine.runAndWait()
                except Exception as e:
                    print("[jarvis] TTS hiba:", e)
            if block:
                _s()
            else:
                t = threading.Thread(target=_s, daemon=True)
                t.start()

    # ---------- Listening (optional) ----------
    def listen(self, timeout=5, phrase_time_limit=8):
        if not self.recognizer:
            raise RuntimeError("Speech recognition library nincs telepítve.")
        with sr.Microphone() as mic:
            self.speak("Figyelek...", block=False)
            audio = self.recognizer.listen(mic, timeout=timeout, phrase_time_limit=phrase_time_limit)
            try:
                # prefer offline pocketsphinx if available
                if hasattr(self.recognizer, "recognize_sphinx"):
                    return self.recognizer.recognize_sphinx(audio)
                else:
                    return self.recognizer.recognize_google(audio)
            except Exception as e:
                raise RuntimeError(f"Nem sikerült felismerni: {e}")

    # ---------- Chat / NLP ----------
    def chat(self, prompt, conversation_memory=True):
        # save prompt to memory
        if conversation_memory:
            self.memory.setdefault("conversations", []).append({"role": "user", "text": prompt, "at": datetime.utcnow().isoformat()})
        # If OpenAI is available and key set, call it.
        if openai and self.openai_key:
            try:
                resp = openai.ChatCompletion.create(
                    model="gpt-4o-mini" if False else "gpt-4o-mini", # placeholder - user can change
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=300,
                )
                text = resp["choices"][0]["message"]["content"].strip()
                if conversation_memory:
                    self.memory.setdefault("conversations", []).append({"role": "jarvis", "text": text, "at": datetime.utcnow().isoformat()})
                self.save_memory()
                return text
            except Exception as e:
                print("[jarvis] OpenAI hiba, fallback: ", e)
        # Simple fallback rule-based reply
        return self._fallback_reply(prompt)

    def _fallback_reply(self, prompt):
        p = prompt.lower()
        if any(w in p for w in ["szia", "hello", "hi"]):
            return "Szia! Miben segíthetek?"
        if "idő" in p or "hány" in p and "óra" in p:
            return f"Most: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        if "név" in p:
            return "A nevem JARVIS."
        return "Értem — erről még tanulnom kell. Használhatod a 'help' parancsot a parancsok listájához."

    # ---------- Command handlers ----------
    def cmd_help(self, _args=None):
        commands = {
            "say <text>": "JARVIS kimondja a <text>-et és kiírja.",
            "chat <text>": "Válasz GPT-szerűen (ha OpenAI key be van állítva) vagy fallback-tel.",
            "listen": "Beszéd felismerés (ha telepítve van a SpeechRecognition).",
            "sysinfo": "Rendszerinformációk (CPU, RAM) -- psutil szükséges.",
            "openfile <path>": "Megnyit egy fájlt alapértelmezett programmal (platformfüggő).",
            "run <command>": "Futtat egy shell parancsot (vigyázz!).",
            "memory show": "Megmutatja a memóriát.",
            "memory add <key> <value>": "Hozzáad egy jegyzetet a memóriához.",
            "plugins list": "Listázza az aktív plugineket.",
            "exit": "Kilépés.",
        }
        lines = [f"{k}: {v}" for k, v in commands.items()]
        return "\n".join(lines)

    def cmd_say(self, args):
        text = args.strip()
        self.speak(text)
        return "OK"

    def cmd_chat(self, args):
        resp = self.chat(args)
        self.speak(resp)
        return resp

    def cmd_listen(self, args=None):
        try:
            text = self.listen()
            return f"Felismert: {text}"
        except Exception as e:
            return f"Hiba a beszédfelismerésnél: {e}"

    def cmd_sysinfo(self, args=None):
        if not psutil:
            return "psutil nincs telepítve. Telepítsd: pip install psutil"
        cpu = psutil.cpu_percent(interval=0.5)
        mem = psutil.virtual_memory()
        return f"CPU: {cpu}% | RAM: {mem.percent}% ({mem.used//1024//1024}MB/{mem.total//1024//1024}MB)"

    def cmd_openfile(self, args):
        path = args.strip().strip('"')
        if not path:
            return "Adj meg egy fájlutat!"
        p = Path(path)
        if not p.exists():
            return "A megadott fájl nem létezik."
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(p))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(p)])
            else:
                subprocess.run(["xdg-open", str(p)])
            return "Megnyitva."
        except Exception as e:
            return f"Hiba megnyitáskor: {e}"

    def cmd_run(self, args):
        if not args:
            return "Adj meg egy parancsot."
        try:
            # security note: executing arbitrary commands is potentially dangerous
            completed = subprocess.run(args, shell=True, capture_output=True, text=True, timeout=20)
            out = (completed.stdout or "").strip()
            err = (completed.stderr or "").strip()
            return f"STDOUT:\n{out}\nSTDERR:\n{err}" if (out or err) else "Parancs futott, nincs kimenet."
        except Exception as e:
            return f"Hiba a parancs futtatásakor: {e}"

    def cmd_memory(self, args):
        parts = shlex.split(args or "")
        if not parts:
            return json.dumps(self.memory, ensure_ascii=False, indent=2)
        if parts[0] == "show":
            return json.dumps(self.memory, ensure_ascii=False, indent=2)
        if parts[0] == "add" and len(parts) >= 3:
            key = parts[1]
            value = " ".join(parts[2:])
            self.memory.setdefault("notes", {})[key] = value
            self.save_memory()
            return "Jegyzet hozzáadva."
        return "Ismeretlen memory parancs."

    # ---------- Plugin system ----------
    def load_plugins(self):
        self.plugins = {}
        for p in PLUGINS_DIR.glob("*.py"):
            try:
                name = p.stem
                spec = {}
                # load plugin in separate namespace
                with open(p, "r", encoding="utf-8") as fh:
                    code = fh.read()
                ns = {"__file__": str(p)}
                exec(code, ns)
                if "register" in ns and callable(ns["register"]):
                    ns["register"](self)
                    self.plugins[name] = ns
            except Exception as e:
                print(f"[jarvis] Nem sikerült betölteni plugin {p}: {e}")

    def cmd_plugins(self, args):
        parts = shlex.split(args or "")
        if not parts:
            return "Plugins parancs: list"
        if parts[0] == "list":
            return "\n".join(self.plugins.keys()) if self.plugins else "Nincsenek pluginek."
        return "Ismeretlen plugins parancs."

    # ---------- Main loop ----------
    def handle_command(self, raw):
        raw = raw.strip()
        if not raw:
            return ""
        parts = raw.split(" ", 1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""
        try:
            if cmd == "help":
                return self.cmd_help(args)
            if cmd == "say":
                return self.cmd_say(args)
            if cmd == "chat":
                return self.cmd_chat(args)
            if cmd == "listen":
                return self.cmd_listen(args)
            if cmd == "sysinfo":
                return self.cmd_sysinfo(args)
            if cmd == "openfile":
                return self.cmd_openfile(args)
            if cmd == "run":
                return self.cmd_run(args)
            if cmd == "memory":
                return self.cmd_memory(args)
            if cmd == "plugins":
                return self.cmd_plugins(args)
            if cmd == "exit" or cmd == "quit":
                self.running = False
                return "Viszlát!"
            # plugin command routing: if a plugin registered a handler for cmd
            for name, ns in self.plugins.items():
                if "commands" in ns and cmd in ns["commands"]:
                    try:
                        return ns["commands"][cmd](self, args)
                    except Exception as e:
                        return f"Plugin hiba: {e}"
            # default: fallback chat
            return self.cmd_chat(raw)
        except Exception as e:
            return f"Hiba a parancs feldolgozásakor: {e}"

    def repl(self):
        self.speak("JARVIS elindult. Írd be a 'help' parancsot a listához.")
        try:
            while self.running:
                inp = input("user> ")
                out = self.handle_command(inp)
                if out:
                    print(out)
        except KeyboardInterrupt:
            print("\nKilépés...")
        finally:
            self.save_memory()


if __name__ == "__main__":
    jarvis = Jarvis()
    jarvis.repl()
