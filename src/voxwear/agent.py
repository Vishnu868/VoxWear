"""Agentic AI core: context memory + intent understanding + response generation.

Backends:
  "offline"                 deterministic on-device reasoner (default; no network, no GPU).
                            Uses the same inputs as the LLM: intent, conversation memory and
                            the YOLO scene description.
  "ollama:<model>"          any local model served by Ollama, e.g. ollama:qwen3:4b,
                            ollama:gemma3:4b, ollama:llama3.2:3b
  "openai:<model>"          OpenAI-compatible API (needs OPENAI_API_KEY; OPENAI_BASE_URL works
                            for other compatible servers)

Every LLM reply passes the same post-processing as the offline reasoner: brevity (at most
two sentences), politeness and a safety rule for medical alerts.  If an LLM call fails the
agent falls back to the offline reasoner so the wearer is never left without output.
"""
import json
import os
import re
import urllib.request
from collections import deque

from .intents import SILENT_INTENTS, URGENT_INTENTS, phrase_of

SYSTEM_PROMPT = """You are VoxWear, a communication assistant worn by a person who may be
speech- or hearing-impaired. Inputs arrive as recognised hand gestures (with an intent),
transcribed speech from people nearby, and a description of objects in view.
Think step by step: (1) what does the user want, (2) what context is available,
(3) what is the most helpful reply. Then answer in ONE or TWO short, polite sentences
suitable to be spoken aloud on the user's behalf. Use the environment to give concrete, spatial help.
Never give unsafe medical instructions; for medical alerts, ask the listener to get help."""

DRINK_OBJECTS = ("bottle", "cup", "wine glass")
FOOD_OBJECTS = ("banana", "apple", "sandwich", "orange", "pizza", "donut", "cake", "bowl")
QUESTION_WORDS = ("what", "where", "when", "who", "how", "why", "do ", "does ", "are ", "is ",
                  "can ", "could ", "would ", "will ", "should ", "shall ")


def _find(env: str, words) -> str | None:
    for w in words:
        m = re.search(rf"(an? |\d+ ){re.escape(w)}s? (on your left|on your right|ahead)", env)
        if m:
            return f"{w} {m.group(2).replace('your', 'my')}"
    return None


def postprocess(text: str, max_sentences: int = 2) -> str:
    text = " ".join(text.replace("\n", " ").split()).strip().strip('"')
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:max_sentences]).strip()


class VoxWearAgent:
    def __init__(self, backend: str = "offline", memory_size: int = 10,
                 temperature: float = 0.7, max_tokens: int = 150):
        self.provider, _, self.model = backend.partition(":")
        self.memory = deque(maxlen=memory_size)
        self.environment = "unknown"
        self.temperature, self.max_tokens = temperature, max_tokens
        self.state = "IDLE"                         # IDLE -> PROCESSING -> RESPONDING -> IDLE

    # ------------------------------------------------------------------ context
    def update_environment(self, description: str):
        self.environment = description

    def last_speech(self) -> str | None:
        for turn in reversed(self.memory):
            if turn["role"] == "user" and turn["content"].startswith("[Speech]"):
                return turn["content"][len("[Speech] "):].strip('"')
        return None

    def recent_intents(self, n: int = 4):
        return [t.get("intent") for t in list(self.memory)[-2 * n:] if t["role"] == "user" and t.get("intent")]

    # ------------------------------------------------------------------ offline reasoner
    def _offline(self, gesture: dict | None, speech: str | None) -> str:
        env = self.environment if self.environment != "unknown" else ""
        if speech is not None:
            s = speech.strip()
            if s.lower().startswith(QUESTION_WORDS) or s.endswith("?"):
                return f'They asked: "{s}" Answer with a gesture: thumbs-up for yes, thumbs-down for no.'
            return f'They said: "{s}"'
        intent, g = gesture["intent"], gesture["gesture"]
        base = gesture.get("phrase") or phrase_of(g)
        if intent in SILENT_INTENTS:
            return ""
        q = self.last_speech()
        asked = bool(q) and (q.lower().startswith(QUESTION_WORDS) or q.endswith("?"))
        if intent == "medical_alert":
            if self.recent_intents().count("medical_alert") >= 1:
                return "This is urgent: I am still in pain. Please call a nurse or doctor now."
            return "I am in pain. Please get help."
        if intent == "drink_request":
            obj = _find(env, DRINK_OBJECTS)
            return f"I'd like some water. Could you pass me the {obj}?" if obj else "I'd like some water, please."
        if intent == "give_request":
            obj = _find(env, DRINK_OBJECTS + FOOD_OBJECTS + ("cell phone", "remote", "book", "laptop"))
            return f"Could you give me the {obj}?" if obj else base
        if intent == "call_request":
            return "Please call someone for me. I need assistance."
        if intent in ("affirm", "deny") and asked:
            return ("Yes, please." if intent == "affirm" else "No, thank you.") + f' (to: "{q}")'
        if intent == "number" and asked:
            return base.rstrip(".") + "."
        if intent == "attention":
            obj = _find(env, ("person", "door", "chair", "car", "tv", "laptop", "bottle"))
            return f"Look over there, at the {obj.split(' on ')[0]}." if obj else base
        return base

    # ------------------------------------------------------------------ LLM backends
    def _build_messages(self, user_turn: str):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs += [{"role": t["role"], "content": t["content"]} for t in self.memory]
        msgs.append({"role": "user", "content": f"{user_turn}\nEnvironment: {self.environment}"})
        return msgs

    def _call_llm(self, messages) -> str:
        if self.provider == "openai":
            from openai import OpenAI
            r = OpenAI().chat.completions.create(model=self.model, messages=messages,
                                                 temperature=self.temperature, top_p=0.9,
                                                 max_tokens=self.max_tokens)
            return r.choices[0].message.content.strip()
        if self.provider == "ollama":
            payload = json.dumps({"model": self.model, "messages": messages, "stream": False,
                                  "options": {"temperature": self.temperature, "top_p": 0.9,
                                              "num_predict": self.max_tokens}}).encode()
            req = urllib.request.Request(os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat"),
                                         data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())["message"]["content"].strip()
        raise ValueError(f"Unknown LLM provider: {self.provider}")

    # ------------------------------------------------------------------ public API
    def respond(self, *, gesture: dict | None = None, speech: str | None = None) -> str:
        if gesture:
            gesture = {**gesture}
            gesture.setdefault("intent", "unknown")
            user_turn = (f"[Gesture] '{gesture['gesture']}' (intent: {gesture['intent']}, "
                         f"confidence {gesture.get('confidence', 1.0):.0%})")
            intent = gesture["intent"]
        elif speech:
            user_turn, intent = f'[Speech] "{speech}"', None
        else:
            raise ValueError("Need a gesture or speech input")
        self.state = "PROCESSING"
        if gesture and intent in SILENT_INTENTS:
            reply = ""
        elif self.provider == "offline":
            reply = self._offline(gesture, speech)
        else:
            try:
                reply = postprocess(self._call_llm(self._build_messages(user_turn)))
            except Exception:
                reply = self._offline(gesture, speech)          # graceful degradation
            if gesture and intent in URGENT_INTENTS and "help" not in reply.lower():
                reply = postprocess(reply + " Please get help.")
        self.state = "RESPONDING"
        self.memory.append({"role": "user", "content": user_turn, "intent": intent})
        self.memory.append({"role": "assistant", "content": reply})
        self.state = "IDLE"
        return reply
