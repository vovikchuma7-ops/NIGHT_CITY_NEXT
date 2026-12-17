"""Checks independent of the reviewing model. Never evaluate user code."""
import re


def reviewed_answer(answer: str, status: str) -> str:
    """Show the real reviewer status once, preserving prose and code examples."""
    lines = []
    fence = None
    for line in answer.splitlines():
        stripped = line.strip()
        if stripped.startswith(("\x60\x60\x60", "~~~")):
            if fence is None:
                fence = stripped[:3]
            elif stripped.startswith(fence):
                fence = None
        label = stripped.strip("# *>-").replace("**", "").strip()
        if not fence and re.fullmatch(
            r"(?:(?:вердикт|verdict)\s*:\s*){1,2}(?:PASS|NEEDS_WORK|UNCLEAR|UNAVAILABLE)?",
            label, re.I,
        ):
            continue
        lines.append(line)
    return f"VERDICT: {status.upper()}\n\n" + "\n".join(lines).strip()


def citations(answer: str, results: list[dict]) -> tuple[list[str], set[str]]:
    prose = re.sub(r"~{3,}[\s\S]*?~{3,}|\x60{3,}[\s\S]*?\x60{3,}|\x60[^\x60\n]*\x60", "", answer)
    links = re.findall(r"(?<!!)\[[^\]\n]+\]\((https?://[^\s)]+)\)", prose)
    urls = set()
    for item in results:
        if item.get("tool") == "web_fetch" and item.get("ok") is True:
            header, marker, body = str(item.get("result", "")).partition("\nEXTRACTED_TEXT_BEGIN\n")
            if (not marker or not body.partition("EXTRACTED_TEXT_END")[0].strip()
                    or not header.startswith("WEB_FETCH_EVIDENCE\n") or "FETCH_ERROR:" in header
                    or not re.search(r"(?m)^HTTP_STATUS: 2\d\d\s*$", header)):
                continue
            urls.update(url.split("#", 1)[0] for url in re.findall(
                r"(?m)^(?:REQUESTED|FINAL)_URL: (https?://\S+)", header))
    return links, urls


def exact_python_output(request: str) -> bool:
    return bool(
        re.search(r"\bpython\b|\bprint\s*\(", request, re.I)
        and re.search(r"\b(?:точн\w* вывод\w*|строку вывода|exact output|stdout only)\b", request, re.I)
    )


def stdout_issue(request: str, answer: str, results: list[dict]) -> tuple[str, str] | None:
    exact = exact_python_output(request)
    if not exact and not (re.search(r"\bstdout\b", request, re.I)
                          and re.search(r"\brun_python\b", request, re.I)):
        return None
    outputs = []
    for item in results:
        if item.get("tool") != "run_python" or not item.get("ok"):
            continue
        header, marker, body = str(item.get("result", "")).partition("--- stdout ---")
        if marker and re.search(r"(?m)^returncode: 0\s*$", header):
            outputs.append(body.partition("--- stderr ---")[0].strip())
    if not outputs or not outputs[-1]:
        return "unclear", "Точный вывод Python не подтверждён результатом run_python."
    expected = outputs[-1]
    if exact:
        matches = answer.strip() == expected
    else:
        matches = re.search(r"(?<!\w)" + re.escape(expected) + r"(?!\w)", answer)
    if not matches:
        return "needs_work", "VERDICT: NEEDS_WORK\nThe answer does not match the observed stdout."
    return None


def order_issue(request: str, answer: str) -> tuple[str, str | None] | None:
    """Check short labelled sequences against unambiguous before/after clauses."""
    if not re.search(r"\b(?:порядк\w*|последовательност\w*|order|sequence)\b", request, re.I):
        return None
    if not re.fullmatch(r"[\sA-Za-zА-Яа-яЁё,→>\-.*]+", answer):
        return None
    declarations = re.findall(
        r"(?<!\w)([A-ZА-ЯЁ])\s*[:—–-]\s*([^\n,.;:!?]+)", request
    )
    labels = {key for key, _ in declarations}
    if len(labels) < 2 or len(labels) != len(declarations):
        return None
    tokens = re.findall(r"[^\W\d_]+", answer.upper())
    if len(tokens) == 1 and set(tokens[0]) <= labels:
        tokens = list(tokens[0])
    if not tokens or not set(tokens) <= labels:
        return None
    # Permit common Russian case endings. Discard terms shared by two steps.
    def stem(word: str) -> str:
        if len(word) < 4:
            return word.casefold()
        return re.sub(r"(?:ия|ие|ии|ию|а|у|ы|и|е|я)$", "", word.casefold())

    owners: dict[str, set[str]] = {}
    for key, name in declarations:
        for term in [key, *re.findall(r"\w+", name)]:
            owners.setdefault(stem(term), set()).add(key)

    def identify(fragment: str) -> str | None:
        keys = set()
        for term in re.findall(r"\w+", fragment):
            candidates = owners.get(stem(term), set())
            if len(candidates) == 1:
                keys.update(candidates)
        return next(iter(keys)) if len(keys) == 1 else None

    dependencies = {label: set() for label in labels}
    for clause in re.split(r"[,.;!?\n]", request):
        if re.search(r"\b(?:не|not|или|or|если|if)\b", clause, re.I):
            continue
        parts = re.split(r"\b(до|перед|после|before|after)\b", clause.casefold())
        if len(parts) != 3:
            continue
        left, right = identify(parts[0]), identify(parts[2])
        if not left or not right or left == right:
            continue
        if parts[1] in ("после", "after"):
            left, right = right, left
        dependencies[right].add(left)
    if not any(dependencies.values()):
        return None
    issue = None
    if len(tokens) != len(labels) or set(tokens) != labels:
        issue = "Use each declared step label exactly once."
    else:
        for step, parents in dependencies.items():
            for parent in parents:
                if tokens.index(parent) > tokens.index(step):
                    issue = f"Step {parent} must precede {step}."
    spaced = re.search(r"\b(?:через пробел|space[- ]separated)\b", request, re.I)
    if spaced and " ".join(tokens) != answer.strip():
        issue = issue or "Separate labels with spaces."
    if not issue:
        return None
    if not spaced:
        return issue, None

    # Only propose a replacement when every step has a unique position.
    ordered = []
    while labels:
        ready = [step for step in labels if not dependencies[step].intersection(labels)]
        if len(ready) != 1:
            return issue, None
        labels.remove(ready[0])
        ordered.append(ready[0])
    return issue, " ".join(ordered)
