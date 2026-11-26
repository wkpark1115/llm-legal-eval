# Stage 5: map-reduce reading.
# MAP:    split each opinion (footnotes included, syllabus removed) into ~3K-token chunks,
#         ask the 9B the same question of every chunk, get structured findings back.
# CHECK:  verify every extracted quotation with the quote checker; drop the ones that fail.
# REDUCE: one final call that sees only the verified findings (not the documents) and
#         answers the two questions.
# SCORE:  check, by keyword, whether the points the 9B missed before were found.

import json, datetime, re, time, io, contextlib
from pathlib import Path
import ollama
from quotecheck import check_quotes

MODEL = "qwen3.5:9b"
folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
z = (folder / "zinermon.txt").read_text(encoding="utf-8")
l = (folder / "loudermill.txt").read_text(encoding="utf-8")
m = (folder / "mckinney.txt").read_text(encoding="utf-8")
ALL = z + l + m                       # full texts, for quote checking

QUESTION = ("In the context of state employees, does the violation of procedural due "
            "process depend on post-deprivation process afforded? Are there cases where "
            "the violation was complete once pre-deprivation process was not afforded?")


def strip_syllabus(text):
    return re.sub(r"^===== SYLLABUS[^\n]*\n.*?(?=^=====)", "", text, flags=re.S | re.M)


def make_chunks(case_name, text, max_chars=12000):
    """Split by ===== section headers, then by lines, into pieces of at most ~max_chars
    (about 3K tokens). Each chunk remembers its case and section."""
    chunks = []
    section, buf = "header", []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            chunks.append({"case": case_name, "section": section, "text": body})

    for line in strip_syllabus(text).splitlines():
        if line.startswith("====="):
            flush(); buf = []
            section = line.strip("= ").strip()
            continue
        if sum(len(b) + 1 for b in buf) + len(line) > max_chars:
            flush(); buf = []
        buf.append(line)
    flush()
    return chunks


# ---------------- MAP ----------------
MAP_SCHEMA = {
    "type": "object",
    "properties": {"findings": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "point": {"type": "string"},
            "quote": {"type": "string"},
            "page":  {"type": "string"},
            "kind":  {"type": "string", "enum": ["holding", "reasoning", "remark",
                                                 "cited case", "separate opinion"]}},
        "required": ["point", "quote", "page", "kind"]}}},
    "required": ["findings"]}

MAP_OPTS = {"num_ctx": 12288, "temperature": 0, "num_predict": 3000}


def map_prompt(ch):
    return (
        f"Below is one excerpt from {ch['case']} (section: {ch['section']}). "
        f"Page markers look like [*123]; footnotes start with [fnN].\n\n"
        f"<excerpt>\n{ch['text']}\n</excerpt>\n\n"
        f"Question: {QUESTION}\n\n"
        "List every statement in THIS excerpt that bears on the question, including "
        "footnotes, cases the excerpt cites and what it says about them, and remarks "
        "about how other courts have ruled. For each, give: point (one sentence in your "
        "own words), quote (copied exactly from the excerpt), page (from the nearest "
        "page marker), and kind (holding, reasoning, remark, cited case, or separate "
        "opinion). If nothing in the excerpt bears on the question, return an empty list.")


def quote_status(quote):
    """Run the quote checker silently and return EXACT / NEAR-EXACT / NOT VERBATIM / SHORT."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        check_quotes(f"<quote>{quote}</quote>", ALL)
    out = buf.getvalue()
    if not out.strip():
        return "SHORT", ""
    if "NOT VERBATIM" in out:
        return "NOT VERBATIM", out
    if "NEAR-EXACT" in out:
        return "NEAR-EXACT", out
    return "EXACT", out


chunks = (make_chunks("Zinermon v. Burch, 494 U.S. 113 (1990)", z)
          + make_chunks("Cleveland Bd. of Educ. v. Loudermill, 470 U.S. 532 (1985)", l)
          + make_chunks("McKinney v. Pate, 20 F.3d 1550 (11th Cir. 1994) (en banc)", m))
# skip the case caption and counsel lists: nothing doctrinal there
chunks = [c for c in chunks if c["section"] not in ("header", "COUNSEL", "CAPTION AND COUNSEL")]
print(f"{len(chunks)} chunks")

findings = []
t_map = time.time()
for i, ch in enumerate(chunks, 1):
    t0 = time.time()
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": map_prompt(ch)}],
                    options=MAP_OPTS, think=False, format=MAP_SCHEMA)
    try:
        items = json.loads(r["message"]["content"])["findings"]
    except (json.JSONDecodeError, KeyError):
        print(f"  chunk {i}: could not parse output; skipped")
        continue
    for it in items:
        it["case"], it["section"] = ch["case"], ch["section"]
        it["status"], _ = quote_status(it["quote"])
        findings.append(it)
    print(f"  chunk {i:2d}/{len(chunks)}  {ch['case'][:22]:22s} | {ch['section'][:38]:38s}"
          f" | {len(items)} findings | {round(time.time() - t0)} s")

print(f"\nMAP done in {round(time.time() - t_map)} s: {len(findings)} findings")
for s in ["EXACT", "NEAR-EXACT", "SHORT", "NOT VERBATIM"]:
    print(f"  {s:13s} {sum(f['status'] == s for f in findings)}")

Path("stage5_findings.json").write_text(json.dumps(findings, ensure_ascii=False, indent=1),
                                        encoding="utf-8")

# keep only findings whose quotation checks out
kept = [f for f in findings if f["status"] in ("EXACT", "NEAR-EXACT", "SHORT")]
print(f"kept {len(kept)} findings for the final step (dropped {len(findings) - len(kept)})")


# ---------------- SCORE the MAP step ----------------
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


score(json.dumps(kept, ensure_ascii=False), "Found in MAP findings (verified quotes only):")


# ---------------- REDUCE ----------------
notes = "\n".join(
    f"[{n}] {f['case']} | {f['section']} | p. {f['page']} | {f['kind']}\n"
    f"    point: {f['point']}\n    quote: {f['quote']}"
    for n, f in enumerate(kept, 1))

reduce_prompt = (
    "Below are verified notes extracted from three opinions: Zinermon v. Burch, "
    "Cleveland Bd. of Educ. v. Loudermill, and McKinney v. Pate (11th Cir. en banc). "
    "Every quote has been checked against the opinion text.\n\n"
    f"<notes>\n{notes}\n</notes>\n\n"
    f"Using only these notes, answer the two questions separately:\n"
    f"Q1. In the context of state employees, does the violation of procedural due process "
    f"depend on post-deprivation process afforded?\n"
    f"Q2. Are there cases where the violation was complete once pre-deprivation process "
    f"was not afforded?\n\n"
    "Distinguish Supreme Court law from Eleventh Circuit law, distinguish holdings from "
    "broader remarks, and use footnotes and cited cases where they matter. Cite the "
    "opinion and page for each point, and put each quotation between <quote> and </quote>.")

REDUCE_OPTS = {"num_ctx": 32768, "num_predict": 16384,
               "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

print(f"\nREDUCE: notes are about {len(notes) // 4} tokens")
t0 = time.time()
r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": reduce_prompt}],
                options=REDUCE_OPTS, think=True)
final = r["message"]["content"]
thinking = r["message"].get("thinking") or ""
info = {"seconds": round(time.time() - t0), "output_tokens": r.get("eval_count"),
        "done_reason": r.get("done_reason")}

print(f"===== FINAL =====   {info}")
print(final)
print("\n----- quote check: FINAL -----")
check_quotes(final, ALL)
score(final, "Found in FINAL answer:")

rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
       "experiment": "stage5_map_reduce", "chunks": len(chunks),
       "findings": len(findings), "kept": len(kept),
       "map_options": MAP_OPTS, "reduce_options": REDUCE_OPTS,
       "final": final, "thinking": thinking, "info": info}
with open("results.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
