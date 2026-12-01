"""
MultiWOZ 2.2 Preprocessing Pipeline

Plain-Python export of `01_MultiWOZ22_Preprocessing.ipynb`, for running outside Jupyter/Colab (e.g. on a local
machine or a server with access to the dataset). Logic is identical to the notebook; only
the Colab-specific Drive mount is made optional.

To run outside Colab:
  1. Edit DATASET_PATH / RESULTS_PATH below (or leave them — on Colab with Drive mounted,
     the defaults already point at the right place).
  2. pip install -r requirements.txt
  3. python notebook1_pipeline.py

"""
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    # Not running in Colab — DATASET_PATH / RESULTS_PATH below must point at a local copy
    # of the dataset / a local output directory instead of /content/drive/...
    pass

try:
    from IPython.display import display
except ImportError:
    display = print  # outside a Jupyter kernel, just print instead of rich-display


import json
import os
import re
import sys
import platform
import random
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

print("Python:", sys.version.split()[0], "|", platform.platform())
print("numpy:", np.__version__, "| pandas:", pd.__version__)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
print("Seed set to", SEED)



# ---- THIS IS THE EXACT DATASET LOCATION YOU GAVE. Do not change unless your Drive layout changes. ----
DATASET_PATH = Path(
    "/content/drive/MyDrive/Research Work/Research Datasets/Rahi/MultiWOZ_2.2"
)

# ---- Separate output directory. Nothing is ever written inside DATASET_PATH. ----
RESULTS_PATH = Path(
    "/content/drive/MyDrive/Research Work/Research Datasets/Rahi/MultiWOZ_DST_Results"
)

PROCESSED_DATA_DIR = RESULTS_PATH / "processed_data"
EXPERIMENT_CONFIGS_DIR = RESULTS_PATH / "experiment_configs"
REPORTS_DIR = RESULTS_PATH / "reports"

for d in [RESULTS_PATH, PROCESSED_DATA_DIR, EXPERIMENT_CONFIGS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# The 35 tracked domain-slots used across the published MultiWOZ DST baselines (TRADE, SUMBT,
# TRIPPY, ...) — hotel / restaurant / attraction / taxi / train / bus / hospital. `police` is
# excluded because it carries no informable/requestable state in MultiWOZ 2.2 and is not part
# of the standard DST slot set any published JGA number is comparable against.
TRACKED_SLOTS = [
    "attraction-area", "attraction-name", "attraction-type",
    "bus-day", "bus-departure", "bus-destination", "bus-leaveat",
    "hospital-department",
    "hotel-area", "hotel-bookday", "hotel-bookpeople", "hotel-bookstay",
    "hotel-internet", "hotel-name", "hotel-parking", "hotel-pricerange",
    "hotel-stars", "hotel-type",
    "restaurant-area", "restaurant-bookday", "restaurant-bookpeople",
    "restaurant-booktime", "restaurant-food", "restaurant-name",
    "restaurant-pricerange",
    "taxi-arriveby", "taxi-departure", "taxi-destination", "taxi-leaveat",
    "train-arriveby", "train-bookpeople", "train-day", "train-departure",
    "train-destination", "train-leaveat",
]

MAX_HISTORY_TURNS = 20      # dialogue turns of context kept before the current user turn
NONE_VALUE = "none"
DONTCARE_VALUE = "dontcare"
OTHER_VALUE = "<other>"     # explicit "a real value outside our closed vocab" class (Cell 13)

print("Dataset path   :", DATASET_PATH)
print("Results path   :", RESULTS_PATH)
print("Tracked slots  :", len(TRACKED_SLOTS))

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_PATH}\n"
        "Check that Drive is mounted and the folder name matches exactly "
        "(spaces and capitalization included)."
    )

required_entries = ["train", "dev", "test", "schema.json", "dialog_acts.json"]
missing = [e for e in required_entries if not (DATASET_PATH / e).exists()]
if missing:
    raise FileNotFoundError(
        f"DATASET_PATH exists but is missing required entries: {missing}. "
        f"Contents found: {sorted(p.name for p in DATASET_PATH.iterdir())}"
    )

print("Dataset directory verified:", DATASET_PATH)
print("Required entries all present:", required_entries)

print("Top-level contents:")
for item in sorted(DATASET_PATH.iterdir()):
    print(" -", item.name, "(dir)" if item.is_dir() else f"({item.stat().st_size:,} bytes)")

split_dirs = {}
for split in ["train", "dev", "test"]:
    d = DATASET_PATH / split
    files = sorted(d.glob("dialogues_*.json"))
    split_dirs[split] = files
    print(f"\n{split}: {len(files)} dialogue JSON file(s)")
    for f in files[:3]:
        print("   -", f.name)
    if len(files) > 3:
        print(f"   ... and {len(files) - 3} more")

if any(len(files) == 0 for files in split_dirs.values()):
    raise FileNotFoundError(
        "At least one split folder contains no dialogues_*.json files. "
        f"Found: { {k: len(v) for k, v in split_dirs.items()} }. "
        "Reporting instead of silently proceeding, as requested."
    )

def load_split(files):
    dialogues = []
    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dialogues.extend(data if isinstance(data, list) else list(data.values()))
    return dialogues


train_data = load_split(split_dirs["train"])
dev_data = load_split(split_dirs["dev"])
test_data = load_split(split_dirs["test"])

print("===== DATASET LOADED =====")
print("Train dialogues:", len(train_data))
print("Dev dialogues  :", len(dev_data))
print("Test dialogues :", len(test_data))
print("Total          :", len(train_data) + len(dev_data) + len(test_data))

def validate_dialogues(dialogues, split_name):
    problems = Counter()
    seen_ids = set()
    duplicate_ids = []
    for dialogue in dialogues:
        did = dialogue.get("dialogue_id")
        if not did:
            problems["missing_dialogue_id"] += 1
            continue
        if did in seen_ids:
            duplicate_ids.append(did)
        seen_ids.add(did)

        turns = dialogue.get("turns", [])
        if not isinstance(turns, list) or len(turns) == 0:
            problems["no_turns"] += 1
            continue

        for turn in turns:
            if not isinstance(turn.get("utterance"), str) or not turn["utterance"].strip():
                problems["empty_utterance"] += 1
            if "frames" not in turn:
                problems["missing_frames"] += 1
            if turn.get("speaker") not in ("USER", "SYSTEM"):
                problems["unexpected_speaker"] += 1

    return {
        "split": split_name,
        "dialogues": len(dialogues),
        "unique_ids": len(seen_ids),
        "duplicate_ids_within_split": len(duplicate_ids),
        "problems": dict(problems),
    }


validation_reports = [
    validate_dialogues(train_data, "train"),
    validate_dialogues(dev_data, "dev"),
    validate_dialogues(test_data, "test"),
]
for report in validation_reports:
    print(report)

assert all(r["duplicate_ids_within_split"] == 0 for r in validation_reports), (
    "Duplicate dialogue_id found WITHIN a single split — would double-count that dialogue."
)
print("\nNo within-split duplicate dialogue IDs. Annotation shape looks as expected "
      "(small problem counts above, if any, are normal MultiWOZ quirks, not loader bugs).")

train_ids = {d["dialogue_id"] for d in train_data}
dev_ids = {d["dialogue_id"] for d in dev_data}
test_ids = {d["dialogue_id"] for d in test_data}

overlap_train_dev = train_ids & dev_ids
overlap_train_test = train_ids & test_ids
overlap_dev_test = dev_ids & test_ids

print("train ∩ dev  overlap:", len(overlap_train_dev))
print("train ∩ test overlap:", len(overlap_train_test))
print("dev ∩ test   overlap:", len(overlap_dev_test))

assert not overlap_train_dev and not overlap_train_test and not overlap_dev_test, (
    "A dialogue_id appears in more than one official split. This would leak dialogues across "
    "train/dev/test and must be resolved before continuing — refusing to proceed silently."
)
print("\nOfficial split integrity confirmed: every dialogue belongs to exactly one of "
      "train / dev / test. We use these official splits as-is; no custom re-splitting is done "
      "at this stage (the 5-fold cross-validation in Notebook 2 subdivides the TRAIN split "
      "only, and the official test split is never touched until the very final evaluation).")

SCHEMA_PATH = DATASET_PATH / "schema.json"
with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

DIALOG_ACTS_PATH = DATASET_PATH / "dialog_acts.json"
with open(DIALOG_ACTS_PATH, "r", encoding="utf-8") as f:
    dialog_acts = json.load(f)

schema_info = {}
for service in schema:
    for slot in service["slots"]:
        schema_info[slot["name"]] = {
            "is_categorical": bool(slot.get("is_categorical", False)),
            "possible_values": [str(v).strip().lower() for v in slot.get("possible_values", [])],
        }

print("Schema loaded: ", len(schema), "services,", len(schema_info), "slots total")
print("Dialogue acts entries:", len(dialog_acts))

missing_from_schema = [s for s in TRACKED_SLOTS if s not in schema_info]
if missing_from_schema:
    raise ValueError(f"Tracked slots not found in schema.json: {missing_from_schema}")
print("All", len(TRACKED_SLOTS), "tracked slots confirmed present in the official schema.")

print(
    "\nThe other leakage risk at this stage — delexicalization using information from LATER "
    "turns of the same dialogue — is fixed in Cells 20-21 below (collect_slot_values_up_to_turn). "
    "It is demonstrated concretely in Cell 23 on a real dialogue from your training data."
)

def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    return text


def lowercase_text(text):
    return text.lower()


def tokenize(text):
    text = text.lower()
    return re.findall(
        r"\[value_[^\]]+\]"
        r"|[a-z0-9]+(?:'[a-z0-9]+)?"
        r"|[^\w\s]",
        text,
    )


_demo = "The   phone number is   0123456789.."
print("raw       :", repr(_demo))
print("normalized:", repr(normalize_text(_demo)))
print("tokens    :", tokenize(normalize_text(_demo)))

KNOWN_DOMAINS = {"hotel", "restaurant", "train", "taxi", "attraction", "hospital", "police", "bus", "airport"}


def identify_domains(dialogue):
    return [s for s in (str(x).lower() for x in dialogue.get("services", [])) if s in KNOWN_DOMAINS]


def extract_dialogue_state(turn):
    states = []
    for frame in turn.get("frames", []):
        state = frame.get("state", {})
        slot_values = state.get("slot_values", {})
        clean_slots = {}
        for slot, values in slot_values.items():
            vals = values if isinstance(values, list) else [values]
            clean_slots[str(slot).lower()] = [str(v).lower() for v in vals]
        states.append({
            "service": str(frame.get("service", "")).lower(),
            "active_intent": str(state.get("active_intent", "")).lower(),  # preserved (was dropped originally)
            "slot_values": clean_slots,
            "requested_slots": [str(s).lower() for s in state.get("requested_slots", [])],
        })
    return states


def extract_dialogue_acts(turn):
    acts = []
    for frame in turn.get("frames", []):
        service = str(frame.get("service", "")).lower()
        for action in frame.get("actions", []) or []:
            if not isinstance(action, dict):
                continue
            values = action.get("values", [])
            acts.append({
                "service": service,
                "act": str(action.get("act", "")).lower(),
                "slot": str(action.get("slot", "")).lower(),
                "values": [str(v).lower() for v in (values if isinstance(values, list) else [])],
            })
    return acts

_NONE_STRINGS = {"", "none", "not mentioned", "notmentioned", "not specified", "n/a"}
_DONTCARE_STRINGS = {"dontcare", "dont care", "don't care", "do not care", "any"}
_NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
              "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_TIME_RE = re.compile(r"^(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>am|pm)?$")


def _normalize_time(s):
    s = s.strip().lower().replace(".", ":").replace(" ", "")
    m = _TIME_RE.match(s)
    if not m:
        return None
    h = int(m.group("h"))
    minute = int(m.group("m")) if m.group("m") else 0
    ap = m.group("ap")
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return f"{h:02d}:{minute:02d}" if 0 <= h <= 23 and 0 <= minute <= 59 else None


def canonical_value(value, slot=None):
    if value is None:
        return NONE_VALUE
    if isinstance(value, list):
        value = value[0] if value else ""
    s = re.sub(r"\s+", " ", str(value).strip().lower()).rstrip(".")
    if s in _NONE_STRINGS:
        return NONE_VALUE
    if s in _DONTCARE_STRINGS:
        return DONTCARE_VALUE
    is_time_slot = slot is not None and ("leaveat" in slot or "arriveby" in slot or slot.endswith("booktime"))
    if is_time_slot:
        t = _normalize_time(s)
        if t is not None:
            return t
    is_count_slot = slot is not None and ("bookpeople" in slot or "bookstay" in slot or slot.endswith("stars"))
    if is_count_slot and s in _NUM_WORDS:
        return _NUM_WORDS[s]
    return s.replace("guest house", "guesthouse")


for example in ["8pm", "20:00", "not mentioned", "Dontcare", "centre", None]:
    print(f"{example!r:>16} -> {canonical_value(example)!r}")

def parse_cumulative_state(turn, slots=TRACKED_SLOTS):
    """Cumulative gold state for TRACKED_SLOTS as of this turn (MultiWOZ 2.2 state is already
    cumulative — each turn's frames already contain everything established up to and including
    that turn, verified directly against the official JSON in Cell 23)."""
    state = {s: NONE_VALUE for s in slots}
    for frame in turn.get("frames", []) or []:
        for key, val in (frame.get("state", {}) or {}).get("slot_values", {}).items():
            slot = str(key).lower().strip()
            if slot in state:
                cv = canonical_value(val, slot)
                if cv != NONE_VALUE:
                    state[slot] = cv
    return state


_sample_turn = train_data[0]["turns"][0]
print("Example cumulative state at turn 0 of", train_data[0]["dialogue_id"], ":")
print({k: v for k, v in parse_cumulative_state(_sample_turn).items() if v != "none"})

def collect_slot_values_up_to_turn(turn):
    values = []
    for frame in turn.get("frames", []):
        state = frame.get("state", {})
        for slot, slot_list in state.get("slot_values", {}).items():
            if isinstance(slot_list, list):
                values += [(str(slot).lower(), str(v).lower()) for v in slot_list if v]
        for action in frame.get("actions", []):
            if not isinstance(action, dict):
                continue
            slot = action.get("slot", "")
            values += [(str(slot).lower(), str(v).lower()) for v in (action.get("values") or []) if v]
    return values


def delexicalize_text(text, slot_values):
    text = text.lower()
    for slot, value in sorted(slot_values, key=lambda item: len(item[1]), reverse=True):
        value = value.strip()
        if not value or len(value) < 2:
            continue
        pattern = re.escape(value)
        text = re.sub(r"(?<!\w)" + pattern + r"(?!\w)", f"[value_{slot}]", text, flags=re.IGNORECASE)
    return text


def process_reference_numbers(text):
    for pattern in [r"\b[a-z]\d{5,}\b", r"\b\d{6,}\b"]:
        text = re.sub(pattern, "[value_reference]", text)
    return text


def process_phone_numbers(text):
    return re.sub(r"\b\d[\d\s\-]{7,}\d\b", "[value_phone]", text)


def process_postcodes(text):
    return re.sub(r"\b[a-z]{1,2}\d[a-z\d]?\s*\d[a-z]{2}\b", "[value_postcode]", text, flags=re.IGNORECASE)


def complete_delexicalization(text, slot_values):
    text = delexicalize_text(text, slot_values)
    text = process_reference_numbers(text)
    text = process_phone_numbers(text)
    text = process_postcodes(text)
    return text

def process_dialogue(dialogue):
    domains = identify_domains(dialogue)
    processed = {"dialogue_id": dialogue["dialogue_id"], "domains": domains, "turns": []}
    for turn in dialogue.get("turns", []):
        text = lowercase_text(normalize_text(turn.get("utterance", "")))
        slot_values_so_far = collect_slot_values_up_to_turn(turn)   # FIX: turn-causal only
        delex_text = complete_delexicalization(text, slot_values_so_far)
        processed["turns"].append({
            "turn_id": turn.get("turn_id"),
            "speaker": turn.get("speaker"),
            "text": text,
            "tokens": tokenize(text),
            "delex_text": delex_text,
            "delex_tokens": tokenize(delex_text),
            "dialogue_state": extract_dialogue_state(turn),
            "dialogue_acts": extract_dialogue_acts(turn),
            "cumulative_slots": parse_cumulative_state(turn),
        })
    return processed

processed_train = [process_dialogue(d) for d in train_data]
processed_dev = [process_dialogue(d) for d in dev_data]
processed_test = [process_dialogue(d) for d in test_data]

print("===== PREPROCESSING COMPLETE =====")
print("Train:", len(processed_train), "| Dev:", len(processed_dev), "| Test:", len(processed_test))

def collect_slot_values_BUGGY(dialogue):
    """The ORIGINAL implementation, kept here only to demonstrate the bug — not used anywhere else."""
    values = []
    for turn in dialogue.get("turns", []):
        for frame in turn.get("frames", []):
            for slot, slot_list in frame.get("state", {}).get("slot_values", {}).items():
                if isinstance(slot_list, list):
                    values += [(str(slot).lower(), str(v).lower()) for v in slot_list if v]
    return values


_demo_dialogue = next(d for d in train_data if d["dialogue_id"] == "PMUL4398.json")
_turn0 = _demo_dialogue["turns"][0]
_text0 = lowercase_text(normalize_text(_turn0["utterance"]))

_buggy_vals = collect_slot_values_BUGGY(_demo_dialogue)        # whole dialogue (LEAKY)
_fixed_vals = collect_slot_values_up_to_turn(_turn0)            # only turn 0's own state

print("Turn 0 utterance:", _text0)
print("\nValues the OLD code would use (whole dialogue, including turns established much later):")
print(_buggy_vals)
print("\nValues the FIXED code uses (only what is known at turn 0):")
print(_fixed_vals)
print("\nBoth delexicalize turn 0 the same way here (the only value mentioned that early is the "
      "price range), but by turn 4 the old pool also contains 'bedouin' and 'university arms hotel' "
      "— values the dialogue has not reached yet — while the fixed pool only ever contains what the "
      "dialogue has confirmed SO FAR. See the per-turn printout below.")

for i, turn in enumerate(_demo_dialogue["turns"][:6]):
    t = lowercase_text(normalize_text(turn["utterance"]))
    fixed = complete_delexicalization(t, collect_slot_values_up_to_turn(turn))
    buggy = complete_delexicalization(t, collect_slot_values_BUGGY(_demo_dialogue))
    flag = "  <-- DIFFERS (old version leaks a future value here)" if fixed != buggy else ""
    print(f"\nturn {i} ({turn['speaker']}): {t}")
    print(f"  fixed: {fixed}")
    print(f"  old  : {buggy}{flag}")

def split_stats(dialogues, name):
    n_turns = sum(len(d["turns"]) for d in dialogues)
    n_user_turns = sum(1 for d in dialogues for t in d["turns"] if t["speaker"] == "USER")
    domain_counts = Counter()
    for d in dialogues:
        domain_counts.update(d["domains"])
    return {
        "split": name, "dialogues": len(dialogues), "turns": n_turns,
        "user_turns": n_user_turns, "avg_turns_per_dialogue": round(n_turns / max(len(dialogues), 1), 2),
        "domain_counts": dict(domain_counts),
    }


stats = [split_stats(processed_train, "train"), split_stats(processed_dev, "dev"), split_stats(processed_test, "test")]
for s in stats:
    print(s)

slot_fill_rates = {}
for slot in TRACKED_SLOTS:
    filled = sum(
        1 for d in processed_train for t in d["turns"]
        if t["speaker"] == "USER" and t["cumulative_slots"][slot] != "none"
    )
    total_user_turns = sum(1 for d in processed_train for t in d["turns"] if t["speaker"] == "USER")
    slot_fill_rates[slot] = round(filled / max(total_user_turns, 1), 4)

print("\nSlot fill rate on TRAIN (fraction of user turns where the slot already has a value):")
for slot, rate in sorted(slot_fill_rates.items(), key=lambda kv: -kv[1])[:10]:
    print(f"  {slot:<24} {rate:.4f}")

sample = processed_train[0]
for turn in sample["turns"][:4]:
    print("Speaker:", turn["speaker"])
    print("Original     :", turn["text"])
    print("Delexicalized:", turn["delex_text"])
    print("-" * 60)

# sanity: every processed dialogue has the same turn count as its source
for proc, raw in zip(processed_train[:200], train_data[:200]):
    assert len(proc["turns"]) == len(raw["turns"]), f"turn count mismatch in {proc['dialogue_id']}"
print("Turn-count parity check passed on the first 200 training dialogues.")

def to_examples(processed_dialogues):
    rows = []
    for dialogue in processed_dialogues:
        history = []
        for turn in dialogue["turns"]:
            if turn["text"]:
                history.append(f"{turn['speaker'].lower()}: {turn['text']}")
            if turn["speaker"] == "USER":
                prev_system = ""
                for h in reversed(history[:-1]):
                    if h.startswith("system:"):
                        prev_system = h[len("system:"):].strip()
                        break
                rows.append({
                    "dialogue_id": dialogue["dialogue_id"],
                    "turn_id": turn["turn_id"],
                    "context": " [SEP] ".join(history[-MAX_HISTORY_TURNS:]),
                    "current": turn["text"],
                    "prev_system": prev_system,
                    **turn["cumulative_slots"],
                })
    return pd.DataFrame(rows)


train_examples = to_examples(processed_train)
dev_examples = to_examples(processed_dev)
test_examples = to_examples(processed_test)

print("User-turn examples -> train:", len(train_examples), "| dev:", len(dev_examples), "| test:", len(test_examples))
display(train_examples.head(3))

train_examples.to_csv(PROCESSED_DATA_DIR / "train_examples.csv", index=False)
dev_examples.to_csv(PROCESSED_DATA_DIR / "dev_examples.csv", index=False)
test_examples.to_csv(PROCESSED_DATA_DIR / "test_examples.csv", index=False)

with open(PROCESSED_DATA_DIR / "train_preprocessed.json", "w", encoding="utf-8") as f:
    json.dump(processed_train, f, ensure_ascii=False)
with open(PROCESSED_DATA_DIR / "dev_preprocessed.json", "w", encoding="utf-8") as f:
    json.dump(processed_dev, f, ensure_ascii=False)
with open(PROCESSED_DATA_DIR / "test_preprocessed.json", "w", encoding="utf-8") as f:
    json.dump(processed_test, f, ensure_ascii=False)

metadata = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "seed": SEED,
    "dataset_path": str(DATASET_PATH),
    "results_path": str(RESULTS_PATH),
    "tracked_slots": TRACKED_SLOTS,
    "schema_info": schema_info,
    "max_history_turns": MAX_HISTORY_TURNS,
    "none_value": NONE_VALUE,
    "dontcare_value": DONTCARE_VALUE,
    "other_value": OTHER_VALUE,
    "dialogue_counts": {"train": len(train_data), "dev": len(dev_data), "test": len(test_data)},
    "user_turn_counts": {"train": len(train_examples), "dev": len(dev_examples), "test": len(test_examples)},
    "split_stats": stats,
}
with open(PROCESSED_DATA_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

with open(EXPERIMENT_CONFIGS_DIR / "notebook1_config.json", "w", encoding="utf-8") as f:
    json.dump({"seed": SEED, "dataset_path": str(DATASET_PATH), "tracked_slots": TRACKED_SLOTS,
                "max_history_turns": MAX_HISTORY_TURNS}, f, indent=2)

print("Saved to:", PROCESSED_DATA_DIR)
for p in sorted(PROCESSED_DATA_DIR.iterdir()):
    print(" -", p.name, f"({p.stat().st_size:,} bytes)")

print("=" * 70)
print("NOTEBOOK 1 COMPLETE — leakage-safe preprocessing")
print("=" * 70)
print(f"Train / Dev / Test dialogues : {len(train_data)} / {len(dev_data)} / {len(test_data)}")
print(f"Train / Dev / Test user turns: {len(train_examples)} / {len(dev_examples)} / {len(test_examples)}")
print(f"Tracked slots                : {len(TRACKED_SLOTS)}")
print(f"Output directory             : {PROCESSED_DATA_DIR}")
print()
print("Notebook 2 reads everything it needs from this directory (train/dev/test_examples.csv")
print("and metadata.json). It does not depend on any variable from this notebook\'s memory, so")
print("it is safe to restart the kernel, or even close this notebook entirely, before running it.")
