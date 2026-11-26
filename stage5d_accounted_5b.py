# Stage 5d: accounted final combine, fed with the full per-case answers from stage 5b (E22).
#
# 1. LOAD    the three per-case answers saved by stage5b_two_level.py in results.jsonl.
# 2. POINTS  code splits them into numbered points; every quotation in a point is re-checked,
#            points with an unverifiable quotation are dropped, and the verified page and
#            section are attached to each point by code.
# 3. FINAL   the model must mark every point USED or DROPPED (with a reason) and then answer,
#            citing point numbers. Code then checks the accounting.
#
# Needs: quotecheck.py and results.jsonl (with the stage5b run) in this folder.

import json, datetime, re, time, io, contextlib
from pathlib import Path
import ollama
from quotecheck import check_quotes

MODEL = "qwen3.5:9b"
folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
texts = {f: (folder / f).read_text(encoding="utf-8")
         for f in ["zinermon.txt", "loudermill.txt", "mckinney.txt"]}


def strip_syllabus(text):
    return re.sub(r"^===== SYLLABUS[^\n]*\n.*?(?=^=====)", "", text, flags=re.S | re.M)


ALL = "".join(texts.values())                                  # with syllabus
ALL_NS = "".join(strip_syllabus(t) for t in texts.values())    # without syllabus

Q1 = ("In the context of state employees, does the violation of procedural due process "
      "depend on post-deprivation process afforded?")
Q2 = ("Are there cases where the violation was complete once pre-deprivation process was "
      "not afforded?")
CITE = (" Cite the opinion and page for each point, and put each quotation between "
        "<quote> and </quote>.")

OPTS = {"num_ctx": 49152, "num_predict": 16000,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

TARGETS = {
    "Logan / established procedure (Zinermon n.3)": r"Logan|established state procedure",
    "Carey / nominal damages (Zinermon n.19)":      r"Carey|nominal damages",
    "Fetner (Zinermon n.2)":                         r"Fetner",
    "McKinney got a Loudermill hearing (1561-62)":   r"all the process due under Loudermill",
    "'refuses' wording (McKinney 1562)":             r"refuses to provide due process",
    "Zinermon 132 'feasibly can provide' rule":      r"feasibly can provide",
    "Loudermill 548 'erred in dismissing'":          r"erred in dismissing",
    "Loudermill 546-47 'holding rests in part'":     r"rests in part on the provisions",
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


def save(label, answer, thinking, info, extra=None):
    rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
           "experiment": "stage5d_accounted_from_5b", "label": label, "answer": answer,
           "thinking": thinking, "info": info, "options": OPTS, **(extra or {})}
    with open("results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------- quote location (from the checker) ----------------
def locate(quote):
    """Return (status, 'p. X' or 'pp. X-Y', section) from the quote checker.
    Search the opinions without the syllabus first, so text that appears in both is
    located in the opinion."""
    for doc in (ALL_NS, ALL):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            check_quotes(f"<quote>{quote}</quote>", doc)
        out = buf.getvalue()
        if not out.strip():
            return "SHORT", "", ""
        status = ("NOT VERBATIM" if "NOT VERBATIM" in out else
                  "NEAR-EXACT" if "NEAR-EXACT" in out else "EXACT")
        if status != "NOT VERBATIM":
            m = re.search(r"(?:EXACT|closest at)\s+(pp?\. [\d\-]+), ([^\n:]+)", out)
            return status, (m.group(1) if m else ""), (m.group(2).strip() if m else "")
    return "NOT VERBATIM", "", ""



# ---------------- 1. LOAD ----------------
case_answers = {}
for line in open("results.jsonl", encoding="utf-8"):
    rec = json.loads(line)
    if rec.get("experiment") == "stage5b_two_level" and rec.get("kind") == "per-case":
        case_answers[rec["label"]] = rec["answer"]          # last run of each case wins
print(f"LOAD: per-case answers for {list(case_answers)}")


# ---------------- 2. POINTS ----------------
QUOTE_RE = re.compile(r"<quote>(.*?)</quote>", re.S)
points, dropped = [], []
for case, answer in case_answers.items():
    short = case.split(",")[0]
    for b in re.split(r"\n(?=\s*(?:[-*\u2022]|\d+\.)\s)", answer):      # split at bullets
        quotes = QUOTE_RE.findall(b)
        if not quotes:
            continue
        checks = [locate(q) for q in quotes]
        if any(st == "NOT VERBATIM" for st, _, _ in checks):
            dropped.append(" ".join(b.split())[:120])
            continue
        where = "; ".join(f"{pg}, {sec}" for st, pg, sec in checks if pg)
        text = " ".join(b.split())
        points.append({"id": f"P{len(points) + 1}", "case": short,
                       "text": f"{text} [verified location: {where}]"})

print(f"POINTS: {len(points)} kept "
      + str({c.split(',')[0]: sum(p['case'] == c.split(',')[0] for p in points)
             for c in case_answers}))
print(f"dropped {len(dropped)} points with an unverifiable quotation:")
for d in dropped:
    print("   ", d)
for name, pat in TARGETS.items():
    hits = [p["id"] for p in points if re.search(pat, p["text"], re.I)]
    print(f"  {'YES' if hits else ' - ':3s}  {name}  {hits}")


# ---------------- 3. FINAL with accounting ----------------
plist = "\n".join(f"{p['id']} [{p['case']}] {p['text']}" for p in points)
final_prompt = (
    "Below are numbered points, each written from one opinion only: Zinermon v. Burch "
    "(Supreme Court), Cleveland Bd. of Educ. v. Loudermill (Supreme Court), and McKinney v. "
    "Pate (Eleventh Circuit, en banc). Every quotation has been verified.\n\n"
    f"<points>\n{plist}\n</points>\n\n"
    "Do two things.\n\n"
    "PART A - ACCOUNTING. For EVERY point, one line in the form\n"
    "  P<n>: USED\n"
    "or\n"
    "  P<n>: DROPPED - <reason: duplicate of P<m> / dissent or concurrence not needed / "
    "not relevant to Q1 or Q2 / other>\n"
    "Points from footnotes, cited cases and other courts may be dropped only with a specific "
    "reason.\n\n"
    "PART B - ANSWER. Answer each question separately:\n"
    f"Q1. {Q1}\nQ2. {Q2}\n"
    "Distinguish Supreme Court law from Eleventh Circuit law. Where McKinney relies on "
    "Zinermon, say whether McKinney applies Zinermon's limits (predictability, feasibility of "
    "pre-deprivation process, officials' delegated authority). After each sentence, cite the "
    "point numbers it rests on, like [P4, P17]. Use every point marked USED. Do not add "
    "anything that is not in the points." + CITE)

final, thinking, info = ask(final_prompt)
save("FINAL", final, thinking, info, {"points": points, "source": "stage5b per-case answers"})
print(f"\n\n===== FINAL =====   {info}")
print(final)

# ---- check the accounting ----
part_b = re.split(r"PART B", final, flags=re.I)[-1]
acct = dict(re.findall(r"\b(P\d+)\s*:\s*(USED|DROPPED)", final))
cited = set(re.findall(r"\bP\d+\b", part_b))
ids = [p["id"] for p in points]
missing = [i for i in ids if i not in acct]
used = [i for i in ids if acct.get(i) == "USED"]
used_not_cited = [i for i in used if i not in cited]
print("\n----- accounting check -----")
print(f"points: {len(ids)} | accounted: {len(ids) - len(missing)} | USED: {len(used)} | "
      f"DROPPED: {sum(v == 'DROPPED' for v in acct.values())}")
print(f"not accounted for: {missing}")
print(f"marked USED but never cited in Part B: {used_not_cited}")
for name, pat in TARGETS.items():
    hits = [p["id"] for p in points if re.search(pat, p["text"], re.I)]
    if hits:
        print(f"  {name}: points {hits} -> " +
              ", ".join(f"{h}={acct.get(h, 'MISSING')}{'+cited' if h in cited else ''}"
                        for h in hits))

print("\n----- quote check: FINAL -----")
check_quotes(final, ALL_NS)
score(part_b, "Found in FINAL answer (Part B):")
