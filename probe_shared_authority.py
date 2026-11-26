# Shared-authority probe.
# The plan comes from code, not from the model:
#   1. For each pair of opinions, find precedents that BOTH majority opinions discuss
#      (case names found by regex, then counted in each opinion; the cases' own names excluded).
#   2. For the top precedents of each pair, collect every majority-opinion paragraph
#      (footnotes included) that mentions it.
#   3. Ask the 9B, with no hint about any answer, how each opinion characterizes and applies
#      that precedent, and whether the two are consistent. It ends with a VERDICT line.
#   4. Quote-check each answer, print a verdict table, and test whether the McKinney 1563 /
#      Zinermon 138 tension was surfaced without being pointed to.
#
# Needs: quotecheck.py and the three .txt files in this folder.

import json, datetime, re, time, collections, itertools
from pathlib import Path
import ollama
from quotecheck import check_quotes

MODEL = "qwen3.5:9b"
folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
FILES = {
    "Zinermon":   ("zinermon.txt",   "Zinermon v. Burch, 494 U.S. 113 (1990)"),
    "Loudermill": ("loudermill.txt", "Cleveland Bd. of Educ. v. Loudermill, 470 U.S. 532 (1985)"),
    "McKinney":   ("mckinney.txt",   "McKinney v. Pate, 20 F.3d 1550 (11th Cir. 1994) (en banc)"),
}
TEXT = {k: (folder / f).read_text(encoding="utf-8") for k, (f, _) in FILES.items()}
ALL = "".join(TEXT.values())

TOP_PER_PAIR = 2      # precedents probed per pair of opinions
MIN_MENTIONS = 2      # a precedent must be mentioned at least this often in each opinion
OPTS = {"num_ctx": 32768, "num_predict": 12000,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}


# ---------- 1. majority-opinion paragraphs, with their page ----------
def majority_paragraphs(text):
    """Paragraphs from the opinion of the court and its footnotes, each with the page it
    starts on (from [*NNN] markers or the footnote's 'at NNN')."""
    out, section, page = [], "", None
    for line in text.splitlines():
        if line.startswith("====="):
            section = line.upper(); continue
        marks = re.findall(r"\[\*(\d+)\]", line)
        start_page = page
        if not line.strip():
            continue
        if "OPINION OF THE COURT" in section:
            out.append((start_page, line))
        elif "FOOTNOTES" in section:
            m = re.match(r"\[fn[^\]]*\] \(opinion of the court; [^)]*? at (\d+)\)", line, re.I)
            if m:
                out.append((int(m.group(1)), line))
        if marks:
            page = int(marks[-1])
    return out


PARAS = {k: majority_paragraphs(t) for k, t in TEXT.items()}

# ---------- 2. shared precedents ----------
NAME = re.compile(r"\b([A-Z][A-Za-z'’.&-]+) v\. [A-Z]")
SKIP = {"Bd.", "Educ.", "United", "State", "States", "City", "County", "Board", "Comm'n",
        "Dept.", "Dep't", "In", "See", "Cf."}


def mentions(key, paras):
    return sum(len(re.findall(rf"\b{re.escape(key)}\b", p)) for _, p in paras)


names = collections.Counter()
for k in FILES:
    for _, p in PARAS[k]:
        for n in NAME.findall(p):
            n = n.strip(".,")
            if len(n) > 2 and n not in SKIP:
                names[n] += 1

probes = []
for a, b in itertools.combinations(FILES, 2):
    rows = []
    for key in names:
        if key in (a, b):                       # skip the two cases' own names
            continue
        ca, cb = mentions(key, PARAS[a]), mentions(key, PARAS[b])
        if ca >= MIN_MENTIONS and cb >= MIN_MENTIONS:
            rows.append((min(ca, cb), key, ca, cb))
    rows.sort(reverse=True)
    print(f"{a} / {b}: shared precedents (mentions in each): "
          + ", ".join(f"{k} ({ca}/{cb})" for _, k, ca, cb in rows[:6]))
    for _, key, ca, cb in rows[:TOP_PER_PAIR]:
        probes.append((a, b, key))
print(f"\n{len(probes)} probes: {[f'{a}-{b}: {k}' for a, b, k in probes]}\n")


# ---------- 3. run the probes ----------
def passages(case, key):
    hits = [(pg, p) for pg, p in PARAS[case] if re.search(rf"\b{re.escape(key)}\b", p)]
    return "\n\n".join(f"(page {pg}) {p}" for pg, p in hits)


results = []
for a, b, key in probes:
    prompt = (
        f"Below are all passages from the majority opinions of two cases that discuss "
        f"{key}.\n\n"
        f"OPINION A: {FILES[a][1]}\n<A>\n{passages(a, key)}\n</A>\n\n"
        f"OPINION B: {FILES[b][1]}\n<B>\n{passages(b, key)}\n</B>\n\n"
        f"1. How does Opinion A characterize {key}, and how does it apply it?\n"
        f"2. How does Opinion B characterize {key}, and how does it apply it?\n"
        f"3. Are the two consistent? Identify any specific point where one opinion's "
        f"application of {key} conflicts with the other's account of {key}'s scope or limits. "
        f"Quote the passages that conflict.\n"
        "Cite the opinion and page for each point, and put each quotation between <quote> and "
        "</quote>.\n"
        "End with two lines:\n"
        "VERDICT: CONSISTENT, TENSION, or CONFLICT\n"
        "MOST SIGNIFICANT POINT: <one sentence>")
    t0 = time.time()
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}],
                    options=OPTS, think=True)
    answer = r["message"]["content"]
    info = {"seconds": round(time.time() - t0), "prompt_tokens": r.get("prompt_eval_count"),
            "output_tokens": r.get("eval_count"), "done_reason": r.get("done_reason")}
    v = re.search(r"VERDICT:\s*\**\s*(CONSISTENT|TENSION|CONFLICT)", answer, re.I)
    msp = re.search(r"MOST SIGNIFICANT POINT:\s*\**\s*(.+)", answer)
    res = {"pair": f"{a} / {b}", "precedent": key,
           "verdict": v.group(1).upper() if v else "?",
           "point": msp.group(1).strip() if msp else "", "answer": answer, "info": info}
    results.append(res)
    with open("results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "probe_shared_authority", **res,
                            "thinking": r["message"].get("thinking") or "", "options": OPTS},
                           ensure_ascii=False) + "\n")
    print(f"===== {a} / {b} : {key} =====   {info}")
    print(answer)
    print("\n----- quote check -----")
    check_quotes(answer, ALL)
    print()


# ---------- 4. summary ----------
print("\n===== SUMMARY =====")
order = {"CONFLICT": 0, "TENSION": 1, "CONSISTENT": 2, "?": 3}
for res in sorted(results, key=lambda r: order[r["verdict"]]):
    print(f"{res['verdict']:10s} {res['pair']:22s} {res['precedent']:12s} {res['point'][:110]}")

target = [res for res in results
          if re.search(r"not sanctioned by the state", res["answer"], re.I)
          and re.search(r"cannot characterize their conduct|only in the sense that it was not "
                        r"an act sanctioned|delegated to them the power", res["answer"], re.I)]
print("\nMcKinney 1563 vs Zinermon 138 surfaced without a hint: "
      + (f"YES, in {[r['pair'] + ' : ' + r['precedent'] + ' (' + r['verdict'] + ')' for r in target]}"
         if target else "no"))
