"""Generate a small synthetic SFT dataset: turn a casual event message into clean JSON.

Each record uses the prompt/completion format that SageMaker AI serverless SFT accepts:
    {"prompt": "...", "completion": "..."}

The prompt never describes the JSON schema, so the base model has to guess the format,
while the fine-tuned model learns it from the examples. That makes the before/after easy to see.

Run:  python generate_data.py          (writes train.jsonl, test.jsonl, test_prompts.jsonl)
"""

import json
import random

SEED = 42
N_TRAIN = 300
N_TEST = 50

INSTRUCTION = "Extract the event details from this message.\n\nMessage: "

TITLES = [
    "team standup", "project kickoff", "budget review", "design critique", "1:1 check-in",
    "sprint planning", "customer demo", "book club", "yoga class", "parent-teacher conference",
    "dentist appointment", "coffee chat", "hiring sync", "quarterly business review", "science fair",
    "piano lesson", "board meeting", "lunch and learn", "volunteer orientation", "soccer practice",
    "model review", "data science reading group", "launch retro", "career coaching session",
    "AI ethics workshop", "hackathon kickoff", "office hours", "town hall", "code review", "study group",
]
LOCATIONS = [
    "Conference Room B", "the library", "Zoom", "Google Meet", "the community center", "Cafe Lumen",
    "Room 204", "the main office", "Lincoln Elementary", "the downtown studio", "Building 7",
    "the park pavilion", "Microsoft Teams", "the school gym", "Seattle Public Library",
]
NAMES = [
    "Priya", "Sam", "Alex", "Maria", "Wei", "Jordan", "Fatima", "Diego", "Hannah", "Kenji",
    "Olivia", "Noah", "Aisha", "Lucas", "Mei", "Ethan", "Sofia", "Omar", "Grace", "Liam",
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def ordinal(n):
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def say_date(y, m, d, r):
    style = r.randint(0, 5)
    if style == 0:
        return f"{MONTHS[m - 1]} {d}, {y}"
    if style == 1:
        return f"{MONTHS_SHORT[m - 1]} {ordinal(d)} {y}"
    if style == 2:
        return f"{m}/{d}/{y}"
    if style == 3:
        return f"{y}-{m:02d}-{d:02d}"
    if style == 4:
        return f"the {ordinal(d)} of {MONTHS[m - 1]} {y}"
    return f"{MONTHS[m - 1]} {ordinal(d)}, {y}"


def say_time(h, mi, r):
    if h == 12 and mi == 0 and r.random() < 0.4:
        return "noon"
    style = r.randint(0, 3)
    h12 = h % 12 or 12
    ampm = "am" if h < 12 else "pm"
    if style == 0:
        return f"{h12}{ampm}" if mi == 0 else f"{h12}:{mi:02d}{ampm}"
    if style == 1:
        return f"{h:02d}:{mi:02d}"
    if style == 2:
        return f"{h12}:{mi:02d} {ampm.upper()}"
    part = "in the morning" if h < 12 else ("in the afternoon" if h < 17 else "in the evening")
    return f"{h12}:{mi:02d} {part}" if mi else f"{h12} o'clock {part}"


def say_duration(minutes, r):
    words = {30: ["30 minutes", "half an hour"], 45: ["45 minutes", "45 mins"],
             60: ["an hour", "1 hour", "60 minutes"], 90: ["an hour and a half", "90 minutes", "1.5 hours"],
             120: ["two hours", "2 hours"], 15: ["15 minutes", "a quick 15 min"], 180: ["three hours", "3 hrs"]}
    return r.choice(words[minutes])


def join_names(names):
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def make_example(r):
    y = r.choice([2026, 2027])
    m = r.randint(1, 12)
    d = r.randint(1, DAYS_IN_MONTH[m - 1])
    h = r.choice([7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
    mi = r.choice([0, 0, 0, 15, 30, 30, 45])
    title = r.choice(TITLES)
    has_loc = r.random() < 0.75
    has_dur = r.random() < 0.7
    n_people = r.choice([0, 0, 1, 1, 2, 2, 3])
    loc = r.choice(LOCATIONS) if has_loc else None
    dur = r.choice([15, 30, 45, 60, 60, 90, 120, 180]) if has_dur else None
    people = r.sample(NAMES, n_people)

    date_s, time_s = say_date(y, m, d, r), say_time(h, mi, r)
    loc_s = (f" on {loc}" if loc in ("Zoom", "Google Meet", "Microsoft Teams") else f" at {loc}") if loc else ""
    dur_s = f" for {say_duration(dur, r)}" if dur else ""
    ppl_s = join_names(people) if people else ""

    templates = [
        f"Hey! Can we do the {title} on {date_s} at {time_s}{loc_s}{dur_s}?" + (f" Inviting {ppl_s}." if people else ""),
        f"Reminder: {title} {date_s}, {time_s}{loc_s}." + (f" It should take {say_duration(dur, r)}." if dur else "") + (f" {ppl_s} will join." if people else ""),
        (f"{ppl_s} and I are meeting" if people else "I'm scheduling") + f" for the {title} on {date_s} at {time_s}{loc_s}{dur_s}.",
        f"Please add to the calendar: {title}, {time_s} on {date_s}{loc_s}{dur_s}." + (f" Attendees: {ppl_s}." if people else ""),
        f"Booked the {title}{loc_s} for {date_s} starting at {time_s}{dur_s}." + (f" cc {ppl_s}" if people else ""),
        f"FYI the {title} moved to {date_s} at {time_s}{loc_s}." + (f" Blocked {say_duration(dur, r)}." if dur else "") + (f" {ppl_s} confirmed." if people else ""),
        f"don't forget {title} {time_s} {date_s}{loc_s}{dur_s}" + (f" w/ {ppl_s}" if people else ""),
    ]
    message = r.choice(templates).replace("  ", " ")

    target = {
        "title": title,
        "date": f"{y}-{m:02d}-{d:02d}",
        "start_time": f"{h:02d}:{mi:02d}",
        "duration_minutes": dur,
        "location": loc,
        "attendees": people,
    }
    return {"prompt": INSTRUCTION + message, "completion": json.dumps(target, ensure_ascii=False)}


def main():
    r = random.Random(SEED)
    seen, rows = set(), []
    while len(rows) < N_TRAIN + N_TEST:
        ex = make_example(r)
        if ex["prompt"] not in seen:
            seen.add(ex["prompt"])
            rows.append(ex)
    train, test = rows[:N_TRAIN], rows[N_TRAIN:]
    with open("train.jsonl", "w") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open("test.jsonl", "w") as f:
        for ex in test:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    # Prompts only, with ids, for collecting model outputs to score.
    with open("test_prompts.jsonl", "w") as f:
        for i, ex in enumerate(test):
            f.write(json.dumps({"id": i, "prompt": ex["prompt"]}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(train)} training and {len(test)} test examples.")


if __name__ == "__main__":
    main()
