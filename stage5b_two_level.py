# Stage 5b: two-level combine of the map findings.
# Level 1: for each case separately, answer the two questions from that case's verified notes.
# Level 2: combine the three per-case answers into one answer to Q1 and Q2.
# Reads stage5_findings.json (written by stage5_mapreduce.py), so the opinions are not re-read.

import json, datetime, re, time
from pathlib import Path
import ollama
from quotecheck import check_quotes

MODEL = "qwen3.5:9b"
folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
ALL = "".join((folder / f).read_text(encoding="utf-8")
              for f in ["zinermon.txt", "loudermill.txt", "mckinney.txt"])

findings = json.loads(Path("stage5_findings.json").read_text(encoding="utf-8"))
kept = [f for f in findings if f["status"] in ("EXACT", "NEAR-EXACT", "SHORT")]

Q1 = ("In the context of state employees, does the violation of procedural due process "
      "depend on post-deprivation process afforded?")
Q2 = ("Are there cases where the violation was complete once pre-deprivation process was "
      "not afforded?")
CITE = (" Cite the opinion and page for each point, and put each quotation between "
        "<quote> and </quote>.")

OPTS = {"num_ctx": 32768, "num_predict": 12000,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

TARGETS = {
    "Logan / established procedure (Zinermon n.3)": r"Logan|established state procedure",
    "Carey / nominal damages (Zinermon n.19)":      r"Carey|nominal damages",
    "Fetner (Zinermon n.2)":                         r"Fetner",
    "McKinney got a Loudermill hearing (1561-62)":   r"all the process due under Loudermill",
    "'refuses' wording (McKinney 1562)":             r"refuses to provide due process",
    "Zinermon 132 'feasibly can provide' rule":      r"feasibly can provide",
    "Loudermill 548 'erred in dismissing'":          r"erred in dismissing",
}


def score(text, title):
    print(f"\n{title}")
    for name, pat in TARGETS.items():
        print(f"  {'YES' if re.search(pat, text, re.I) else ' - ':3s}  {name}")


def ask(prompt):
    t0 = time.time()
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}],
                    options=OPTS, think=True)
    info = {"seconds": round(time.time() - t0), "prompt_tokens": r.get("prompt_eval_count"),
            "output_tokens": r.get("eval_count"), "done_reason": r.get("done_reason")}
    return r["message"]["content"], r["message"].get("thinking") or "", info


def save(label, prompt_kind, answer, thinking, info):
    rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
           "experiment": "stage5b_two_level", "label": label, "kind": prompt_kind,
           "answer": answer, "thinking": thinking, "info": info, "options": OPTS}
    with open("results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------- Level 1: one answer per case ----------------
cases = []
for f in kept:
    if f["case"] not in cases:
        cases.append(f["case"])

case_answers = {}
for case in cases:
    notes_c = [f for f in kept if f["case"] == case]
    notes = "\n".join(
        f"[{n}] {f['section']} | p. {f['page']} | {f['kind']}\n"
        f"    point: {f['point']}\n    quote: {f['quote']}"
        for n, f in enumerate(notes_c, 1))
    prompt = (
        f"Below are verified notes from one opinion: {case}. Every quote has been checked "
        f"against the opinion text. The 'point' lines are another reader's summaries and "
        f"may be wrong: where a point and its quote disagree, follow the quote.\n\n"
        f"<notes>\n{notes}\n</notes>\n\n"
        f"Using only these notes, answer for THIS case alone:\n"
        f"Q1. {Q1}\nQ2. {Q2}\n\n"
        "Separate the opinion of the court from concurrences and dissents. Separate holdings "
        "from broader remarks. Include what footnotes say, and what the opinion says about "
        "other cases and other courts, where it bears on either question." + CITE)
    answer, thinking, info = ask(prompt)
    case_answers[case] = answer
    save(case, "per-case", answer, thinking, info)
    print(f"\n===== {case} =====   {len(notes_c)} notes   {info}")
    print(answer)
    print(f"\n----- quote check -----")
    check_quotes(answer, ALL)
    score(answer, "Found in this case answer:")


# ---------------- Level 2: combine ----------------
parts = "\n\n".join(f"<case name=\"{c}\">\n{a}\n</case>" for c, a in case_answers.items())
final_prompt = (
    "Below are three answers, each written from one opinion only: Zinermon v. Burch "
    "(Supreme Court), Cleveland Bd. of Educ. v. Loudermill (Supreme Court), and McKinney "
    "v. Pate (Eleventh Circuit, en banc).\n\n"
    f"{parts}\n\n"
    f"Combine them into one answer to each question, answered separately:\n"
    f"Q1. {Q1}\nQ2. {Q2}\n\n"
    "Distinguish Supreme Court law from Eleventh Circuit law. Where McKinney relies on "
    "Zinermon, say whether it applies Zinermon's limits. Keep points that come from "
    "footnotes or cited cases. Do not add anything that is not in the three answers." + CITE)

final, thinking, info = ask(final_prompt)
save("FINAL", "combine", final, thinking, info)
print(f"\n\n===== FINAL =====   {info}")
print(final)
print("\n----- quote check: FINAL -----")
check_quotes(final, ALL)
score("\n".join(case_answers.values()), "Found in the three case answers (together):")
score(final, "Found in FINAL answer:")
