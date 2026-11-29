# How far can a local 9B model go on legal analysis?

Can code built around a small, local, open-weight model make it answer an expert question as well as a frontier model? If not, which part of the gap remains? This repository holds the code, source texts, run record and write-up of a case study that tests this. The model is `qwen3.5:9b` (4-bit) running through [Ollama](https://ollama.com) on a laptop GPU. It answers a procedural due process question from three court opinions, and the reference is Claude Opus given the same texts.

Law is a useful test domain because answers can be checked. Every claim should trace to a quotation at a page of a named opinion, so fabrication, misattribution and missed authority can be measured. The same failure modes matter in scientific writing, where a citation must support the claim attached to it.

**Companion study:** [citation-recovery-rag](https://github.com/wkpark1115/citation-recovery-rag) tests this directly on a published physics paper: whether the same 9B model, with a local retrieval pipeline, can restore the references removed from it.

The full write-up is in [`report/`](report/). The experiment-by-experiment log is [`llm_legal_eval_log.txt`](llm_legal_eval_log.txt) (E2 and E5–E28).

*This is a study of model behavior, not legal advice. The author is a physicist, not a lawyer; the doctrinal points were checked against the opinions' text, not by counsel.*

## The question and the sources

> In the context of state employees, does the violation of procedural due process depend on post-deprivation process afforded? Are there cases where the violation was complete once pre-deprivation process was not afforded?

Answering it requires combining a Supreme Court rule, its limits, and a circuit rule that sits in tension with it. The three opinions together come to about 53,000 tokens:

| File | Opinion |
|---|---|
| `zinermon.txt` | *Zinermon v. Burch*, 494 U.S. 113 (1990) |
| `loudermill.txt` | *Cleveland Bd. of Educ. v. Loudermill*, 470 U.S. 532 (1985) |
| `mckinney.txt` | *McKinney v. Pate*, 20 F.3d 1550 (11th Cir. 1994) (en banc) |

All three are opinion texts, which are public domain. Page markers (`[*126]`), section dividers and footnote labels were added; publishers' headnotes are not included.

## Main results

| Configuration | Score (10 doctrinal points) |
|---|---|
| 9B, all three opinions in one prompt (E11) | about 3/8 on the early 8-point rubric |
| 9B, chunked reading, then a free combine (E21–E22) | about 4/10 in the final answer; about 7.5/10 across the per-case answers |
| 9B, chunked reading, then an accounted combine (E24) | about 6.5/10 |
| Claude Opus, same three files, single pass (E25) | about 8/10 |

What the stages showed:
- **Grounding removes invented quotations.** Without the opinions, the 9B invented every case-specific fact. With the source texts in context, it invented no quotation in any run. Its quote errors were unmarked omissions and pin cites off by a page or two. Unquoted claims still needed checking: in two runs it attributed one opinion's reasoning to another or misstated a disposition.
- **Decomposition roughly doubles quality.** Asking one question per opinion raised the score from about 3 to about 6 of 8 rubric points.
- **Chunked reading recovers footnotes.** Authorities in footnotes that the 9B never used from a 50K-token prompt appeared once each opinion was read in chunks of about 3K tokens.
- **Thinking mode fixes consistency, not coverage.** A contradiction that appeared in 3 of 3 runs disappeared with reasoning on.
- **Rules enforced in code beat the same rules stated in the prompt.** Deleting the syllabus in code took syllabus quotations from 6 to 0, after the instruction "don't quote the syllabus" had failed every time.
- **The remaining gap is planning.** Told which two passages to compare, the 9B reasoned correctly. Given only the general question, it called the cases consistent. Code-generated probes (`probe_shared_authority.py`) led it to consider the right comparison, but not to choose it reliably.

Every quotation in every run was checked word by word against the source text by `quotecheck.py`.

**Limits:** one question, with one to three runs per condition, so this is a case study, not a benchmark. The 10 doctrinal points were drawn from Opus's own refined answer, which may favor Opus in the comparison. The rubric was partly designed after seeing answers, and it was scored by an AI assistant, not blind by a legal expert. The Opus runs used the chat app, not the API with matched settings.

## Files

**Source texts:** `zinermon.txt`, `loudermill.txt`, `mckinney.txt`.

**Code:**

| File | What it is |
|---|---|
| `quotecheck.py` | The quotation checker. It normalizes words, splits quotations at ellipses, and reports each piece as EXACT, NEAR-EXACT or NOT VERBATIM, with the page and section where it was found. |
| `stage5_mapreduce.py` | Stage 5: chunked reading with JSON-schema findings, quotation checks and one final combine. Writes `stage5_findings.json`. |
| `stage5b_two_level.py` | Stage 5b: answers per case from the verified notes, then combines them. |
| `stage5c_accounted.py` | Stage 5c: cleaned notes, then an "accounted" combine in which every point must be marked used or dropped. Writes `stage5_findings_clean.json`. |
| `stage5d_accounted_5b.py` | Stage 5d: the accounted combine fed with the full stage-5b per-case answers. |
| `probe_shared_authority.py` | Code-generated comparison probes: precedents discussed in both opinions of a pair, sent to the 9B with a neutral consistency question. |

**Results:**
- `results.jsonl`: every run's prompt, answer, reasoning trace and settings, one JSON record per line.
- `stage5_findings.json` and `stage5_findings_clean.json`: the chunked-reading findings, raw and cleaned.

**Reference answers:**
- `reference_answers.md`: Opus's answers to the same question, with and without web search. Its citations are Opus's own and were not independently verified; one known pin-cite error is noted at the top.
- `opus_answer.txt`: Opus's single-pass answer from the same three files (E25).

**Notes:**
- `llm_legal_eval_log.txt`: the experiment log: setup, the settings that mattered, and every experiment with its findings.
- `report/`: the write-up (PDF).

## Running it

Requirements:
- Python 3.11 with `ollama` (`pip install ollama`).
- [Ollama](https://ollama.com) with the model: `ollama pull qwen3.5:9b`.
- A GPU with about 12 GB of memory. The stage-5 scripts and the three-document prompts use a context of up to 98,304 tokens, which fit entirely on a 12 GB laptop GPU.

Run everything from this folder. The scripts read the opinion texts and `results.jsonl` from here, and they append their own records to `results.jsonl`.

The stages before stage 5 (E2–E20) were run interactively in a notebook, which is not included. Their prompts, answers and settings are in `results.jsonl` from E8 on, and every experiment is described in the log.

Run the stage-5 scripts in order: `stage5_mapreduce.py`, then `stage5b_two_level.py`, `stage5c_accounted.py` and `stage5d_accounted_5b.py`. In Jupyter, use `%run stage5_mapreduce.py` and so on. `probe_shared_authority.py` runs on its own. Runs with thinking on use sampled decoding, so their answers differ from run to run.

## How this was made

I designed the study, chose the question and decided each next step from the previous results. The code was written by Claude (Anthropic) to my specifications, and I ran it. Scoring against the doctrinal points was done by an AI assistant (see Limits), and the reference answers come from Claude Opus.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The opinion texts are public domain. The license does not cover the reference answers, which are model outputs included as data.
