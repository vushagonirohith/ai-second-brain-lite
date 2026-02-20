import os
import json
import re
from datetime import datetime
from typing import Dict, Any, List, Tuple

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

app = Flask(__name__)

MEMORY_FILE = "memory.json"

DEFAULT_MEMORY = {
    "about_user": {
        "name": "",
        "age": "",
        "location": "",
        "work": "",
        "education": "",
        "goals": "",
        "preferences": [],
        "likes": [],
        "dislikes": [],
    },
    "facts": [],      # list of {"ts": "...", "text": "..."}
    "notes": [],      # list of {"ts": "...", "text": "..."} (optional)
}


# ------------------------
# Memory helpers
# ------------------------
def now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def save_memory(mem: Dict[str, Any]) -> None:
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)


def load_memory() -> Dict[str, Any]:
    if not os.path.exists(MEMORY_FILE):
        save_memory(DEFAULT_MEMORY)
        return json.loads(json.dumps(DEFAULT_MEMORY))

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError("memory.json must be an object")

        # Ensure keys exist
        data.setdefault("about_user", {})
        data.setdefault("facts", [])
        data.setdefault("notes", [])

        if not isinstance(data["about_user"], dict):
            data["about_user"] = {}
        if not isinstance(data["facts"], list):
            data["facts"] = []
        if not isinstance(data["notes"], list):
            data["notes"] = []

        # Ensure default fields exist
        for k, v in DEFAULT_MEMORY["about_user"].items():
            data["about_user"].setdefault(k, v)

        # Normalize facts/notes
        data["facts"] = _normalize_items(data["facts"])
        data["notes"] = _normalize_items(data["notes"])

        return data

    except Exception:
        save_memory(DEFAULT_MEMORY)
        return json.loads(json.dumps(DEFAULT_MEMORY))


def _normalize_items(items: Any) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if not isinstance(items, list):
        return out
    for x in items:
        if isinstance(x, str):
            t = x.strip()
            if t:
                out.append({"ts": now_iso(), "text": t})
        elif isinstance(x, dict):
            t = (x.get("text") or "").strip()
            if not t:
                continue
            ts = (x.get("ts") or "").strip() or now_iso()
            out.append({"ts": ts, "text": t})
    return out


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


def pick_relevant_memory(mem: Dict[str, Any], user_msg: str, max_items: int = 10) -> Dict[str, Any]:
    """
    Always include about_user.
    For facts/notes: pick keyword-overlap items; if none, include most recent.
    """
    about_user = mem.get("about_user", {}) or {}
    facts = mem.get("facts", []) or []
    notes = mem.get("notes", []) or []

    q_tokens = set(tokenize(user_msg))

    def score_items(items: List[Dict[str, Any]]) -> List[Tuple[int, Dict[str, Any]]]:
        scored = []
        for it in items:
            t = (it.get("text") or "")
            it_tokens = set(tokenize(t))
            score = len(q_tokens.intersection(it_tokens))
            scored.append((score, it))
        scored.sort(key=lambda x: (x[0], x[1].get("ts", "")), reverse=True)
        return scored

    picked_facts = []
    for s, it in score_items(facts):
        if s <= 0:
            continue
        picked_facts.append(it)
        if len(picked_facts) >= max_items:
            break
    if not picked_facts and facts:
        picked_facts = facts[-max_items:]

    picked_notes = []
    for s, it in score_items(notes):
        if s <= 0:
            continue
        picked_notes.append(it)
        if len(picked_notes) >= max_items:
            break
    if not picked_notes and notes:
        picked_notes = notes[-max_items:]

    return {
        "about_user": about_user,
        "facts": picked_facts,
        "notes": picked_notes
    }


# ------------------------
# Auto memory capture (simple rules)
# ------------------------
def auto_capture(mem: Dict[str, Any], user_msg: str) -> bool:
    """
    Very simple extraction rules (Phase-1):
    - Captures name / age / location / work / likes / dislikes
    - Also adds a 'fact' line when it looks personal.
    Returns True if memory changed.
    """
    changed = False
    msg = user_msg.strip()

    about = mem.get("about_user", {})
    if not isinstance(about, dict):
        about = {}
        mem["about_user"] = about

    # Name
    m = re.search(r"\bmy name is\s+([A-Za-z][A-Za-z\s]{1,40})\b", msg, re.I)
    if m:
        name = m.group(1).strip()
        if name and about.get("name") != name:
            about["name"] = name
            changed = True

    # Age
    m = re.search(r"\b(i am|i'm)\s+(\d{1,3})\s*(years old|yo)?\b", msg, re.I)
    if m:
        age = m.group(2).strip()
        if age and about.get("age") != age:
            about["age"] = age
            changed = True

    # Location
    m = re.search(r"\b(i live in|i am from|my city is)\s+([A-Za-z][A-Za-z\s]{1,50})\b", msg, re.I)
    if m:
        loc = m.group(2).strip()
        if loc and about.get("location") != loc:
            about["location"] = loc
            changed = True

    # Work
    m = re.search(r"\b(i work as|i am a|i'm a)\s+([A-Za-z][A-Za-z\s]{1,60})\b", msg, re.I)
    if m:
        work = m.group(2).strip()
        # Avoid capturing "student" when it's just chatty; but keep it if user says it clearly
        if work and len(work.split()) <= 8:
            if about.get("work") != work:
                about["work"] = work
                changed = True

    # Likes
    m = re.search(r"\b(i like|i love|my favorite)\s+(.+)$", msg, re.I)
    if m:
        liked = m.group(2).strip()
        if liked:
            about.setdefault("likes", [])
            if isinstance(about["likes"], list) and liked not in about["likes"]:
                about["likes"].append(liked)
                changed = True

    # Dislikes
    m = re.search(r"\b(i hate|i dislike|i don't like)\s+(.+)$", msg, re.I)
    if m:
        disliked = m.group(2).strip()
        if disliked:
            about.setdefault("dislikes", [])
            if isinstance(about["dislikes"], list) and disliked not in about["dislikes"]:
                about["dislikes"].append(disliked)
                changed = True

    # If the message looks like a personal fact, store it
    personal_markers = ["my ", "i am", "i'm", "i like", "i love", "i hate", "i work", "i live", "i prefer"]
    if any(pm in msg.lower() for pm in personal_markers):
        mem.setdefault("facts", [])
        fact_text = msg
        # avoid duplicates
        existing = {f.get("text") for f in mem["facts"] if isinstance(f, dict)}
        if fact_text and fact_text not in existing:
            mem["facts"].append({"ts": now_iso(), "text": fact_text})
            changed = True

    return changed


# ------------------------
# Groq call
# ------------------------
def call_groq(user_msg: str, context_mem: Dict[str, Any]) -> str:
    api_key = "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"
    if not api_key:
        return "❌ Missing GROQ_API_KEY in .env"

    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    system_prompt = (
        "You are a friendly, smart personal assistant.\n"
        "You remember facts about the user from MEMORY JSON.\n"
        "If the user asks about themselves (name, goals, preferences, plans), answer using memory.\n"
        "If memory is missing, ask ONE short follow-up question.\n"
        "Otherwise answer normally.\n"
        "Be clear, helpful, and not overly long.\n"
    )

    memory_block = json.dumps(context_mem, ensure_ascii=False, indent=2)

    try:
        client = Groq(api_key=api_key)

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "system", "content": f"MEMORY JSON:\n{memory_block}"},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.7,
        )

        if completion and completion.choices:
            msg = completion.choices[0].message
            if msg and msg.content:
                return msg.content

        return "⚠️ Groq returned an empty response."

    except Exception as e:
        return f"❌ Groq Error: {str(e)}"


# ------------------------
# Routes
# ------------------------
@app.get("/")
def home():
    return render_template("index.html")


@app.get("/memory")
def get_memory():
    return jsonify(load_memory())


@app.post("/memory")
def update_memory():
    mem_in = request.get_json(force=True) or {}
    if not isinstance(mem_in, dict):
        return jsonify({"ok": False, "error": "Invalid JSON body"}), 400

    mem = load_memory()

    # about_user
    about = mem_in.get("about_user", mem.get("about_user", {}))
    if not isinstance(about, dict):
        return jsonify({"ok": False, "error": "about_user must be an object"}), 400

    # lists
    facts = mem_in.get("facts", mem.get("facts", []))
    notes = mem_in.get("notes", mem.get("notes", []))
    if not isinstance(facts, list) or not isinstance(notes, list):
        return jsonify({"ok": False, "error": "facts and notes must be lists"}), 400

    # Ensure defaults for about_user keys
    for k, v in DEFAULT_MEMORY["about_user"].items():
        about.setdefault(k, v)

    # Normalize lists
    mem_new = {
        "about_user": about,
        "facts": _normalize_items(facts),
        "notes": _normalize_items(notes),
    }
    save_memory(mem_new)
    return jsonify({"ok": True})


@app.post("/memory/add_fact")
def add_fact():
    data = request.get_json(force=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text is required"}), 400

    mem = load_memory()
    mem.setdefault("facts", [])
    mem["facts"].append({"ts": now_iso(), "text": text})
    save_memory(mem)
    return jsonify({"ok": True, "total_facts": len(mem["facts"])})


@app.post("/memory/reset")
def reset_memory():
    save_memory(DEFAULT_MEMORY)
    return jsonify({"ok": True})


@app.post("/chat")
def chat():
    data = request.get_json(force=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"reply": "Please type something."})

    mem = load_memory()

    # ✅ Auto-capture personal info into memory
    if auto_capture(mem, message):
        save_memory(mem)

    relevant = pick_relevant_memory(mem, message, max_items=10)
    reply = call_groq(message, relevant)

    return jsonify({"reply": reply})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
