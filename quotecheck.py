import re, difflib


def norm_word(w):
    """Lowercase and keep only letters and digits: 'Court's' -> 'courts'."""
    return re.sub(r"[^a-z0-9]", "", w.lower())

def index_document(document):
    """List every word of the document as (normalized, original, page, section)."""
    words, page, section = [], None, "header"
    for line in document.splitlines():
        if line.startswith("====="):            # section header, e.g. "===== DISSENTING OPINION (...) ====="
            section = line.strip("= ").strip()
            continue
        m = re.match(r"\[fn[^\]]*\] \(([^;)]*)(?:;[^)]*? at (\d+))?\)\s*", line)
        if m:                                   # footnote header: owner and page of the footnote
            section = "FOOTNOTE (" + m.group(1) + ")"
            if m.group(2): page = int(m.group(2))
            line = line[m.end():]
        for tok in line.split():
            pm = re.fullmatch(r"\[\*(\d+)\]", tok)
            if pm:                              # page marker: a new page begins
                page = int(pm.group(1))
                continue
            tok = re.sub(r"\[fn[^\]]*\]", "", tok)   # drop footnote references
            n = norm_word(tok)
            if n:
                words.append((n, tok, page, section))
    return words

def find_exact(q, d):
    """Index where word list q appears in word list d, or -1."""
    if not q:
        return -1
    for i in range(len(d) - len(q) + 1):
        if d[i] == q[0] and d[i:i + len(q)] == q:
            return i
    return -1

def closest(q, d):
    """Best-matching window of the same length; returns (similarity 0-1, start index)."""
    best, best_i, n = 0.0, -1, len(q)
    qs = set(q)
    for i in range(len(d) - n + 1):
        win = d[i:i + n]
        if len(qs.intersection(win)) < 0.3 * n:     # quick skip of unrelated windows
            continue
        r = difflib.SequenceMatcher(None, q, win).ratio()
        if r > best:
            best, best_i = r, i
    return best, best_i

def where(idx, words, n):
    pages = sorted({words[k][2] for k in range(idx, idx + n)})
    p = f"p. {pages[0]}" if len(pages) == 1 else f"pp. {pages[0]}-{pages[-1]}"
    return f"{p}, {words[idx][3]}"

def check_quotes(answer, document, min_words=5):
    words = index_document(document)
    d = [w[0] for w in words]
    quotes = re.findall(r"<quote>(.*?)</quote>", answer, re.S)       # preferred: tagged quotes
    if not quotes:                                                  # fallback: quotation marks
        quotes = re.findall(r'["“]([^"”]+)["”]', answer)
    seen = set()
    for quote in quotes:
        key = " ".join(norm_word(t) for t in quote.split())
        if len(quote.split()) < min_words or key in seen:
            continue
        seen.add(key)
        print("QUOTE:", quote[:90] + ("..." if len(quote) > 90 else ""))
        quote = re.sub(r"\[\*\d+\]|\[fn[^\]]*\]", " ", quote)        # drop copied page/footnote markers
        pieces = [p for p in re.split(r"\s*(?:\.\.\.|…|\. \. \.)\s*", quote) if p.strip()]
        for piece in pieces:
            q = [norm_word(t) for t in piece.split() if norm_word(t)]
            if not q:                        # piece was only punctuation or markers
                continue
            label = "  piece: " if len(pieces) > 1 else "  "
            i = find_exact(q, d)
            if i >= 0:
                print(f"{label}EXACT       {where(i, words, len(q))}")
            else:
                r, j = closest(q, d)
                verdict = "NEAR-EXACT  " if r >= 0.9 else "NOT VERBATIM"
                print(f"{label}{verdict}  similarity {r:.2f} -> compare by eye:")
                if j >= 0:
                    print(f"     closest at {where(j, words, len(q))}: "
                          f"{' '.join(w[1] for w in words[j:j + len(q)])[:110]}")
        if len(pieces) > 1:
            print("  NOTE: quotation joins separate passages with an ellipsis")
        print()
