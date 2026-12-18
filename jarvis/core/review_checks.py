"""Checks independent of the reviewing model. Never evaluate user code."""
import hashlib
import re


def remove_duplicate_review(answer: str) -> str:
    """Drop a trailing reviewer heading only when its entire body is a repeated list."""
    head, sep, body = answer.rpartition("\n### CRITIC\n")
    if not sep or not head or not body.strip():
        return answer
    repeated = body.strip().splitlines()
    if (len(repeated) >= 2 and all(re.match(r"^\d+[.)]\s+\S", line) for line in repeated)
            and "\n" + body.strip() + "\n" in "\n" + head + "\n"
            and not re.search(r"(?m)^\s*(?:\x60{3}|~~~)", answer)):
        return head.rstrip()
    return answer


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
    # A model verdict can sit between the heading and an otherwise identical
    # copied list. Compare again after stripping the model's verdict lines.
    return f"VERDICT: {status.upper()}\n\n" + remove_duplicate_review("\n".join(lines).strip())


_SOURCE_LINK = re.compile(r"(?<!!)\[[^\]\n]+\]\(\s*<?([^\s)>]+)>?\s*\)")


def _citation_prose(answer: str) -> str:
    return re.sub(r"~{3,}[\s\S]*?~{3,}|\x60{3,}[\s\S]*?\x60{3,}|\x60[^\x60\n]*\x60", "", answer)


def cited_lines(answer: str) -> int:
    claims = set()
    for line in _citation_prose(answer).splitlines():
        if _SOURCE_LINK.search(line):
            claim = re.sub(r"^\W*\d*[.)]?\s*", "", _SOURCE_LINK.sub("", line)).strip()
            if re.search(r"\w", claim):
                claims.add(claim.casefold())
    return len(claims)


def example_settings(results: list[dict]) -> set[str]:
    """Names shown only in a short example following a standalone example heading."""
    examples, other = set(), set()
    identifier = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b")
    for record in results:
        if record.get("tool") != "web_fetch" or record.get("ok") is not True:
            continue
        body = str(record.get("result", "")).partition("EXTRACTED_TEXT_BEGIN\n")[2]
        body = body.partition("EXTRACTED_TEXT_END")[0]
        sample_lines = 0
        for line in body.splitlines():
            if re.fullmatch(r"(?:[\w.-]+\s+){0,3}(?:example|пример):?", line.strip(), re.I):
                sample_lines = 6
            elif not line.strip():
                sample_lines = 0
            elif sample_lines:
                examples.update(identifier.findall(line))
                sample_lines -= 1
            else:
                other.update(identifier.findall(line))
    return examples - other


def example_requirement(answer: str, results: list[dict]) -> bool:
    settings = example_settings(results)
    for sentence in re.split(r"(?<=[.!?])\s+|\n", answer):
        if (settings.intersection(re.findall(r"\b\w+\b", sentence))
                and re.search(r"\b(?:must|require[ds]?|mandatory|обязател\w*|требу\w*|необходимо)\b", sentence, re.I)
                and not re.search(r"\b(?:example|пример\w*|например)\b", sentence, re.I)):
            return True
    return False


def citations(answer: str, results: list[dict]) -> tuple[list[str], set[str]]:
    # Include non-web destinations so a valid source cannot mask a file link.
    links = _SOURCE_LINK.findall(_citation_prose(answer))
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
        re.search(r"\b(?:run_)?python\b|\bprint\s*\(", request, re.I)
        and re.search(r"\b(?:точн\w* вывод\w*|строку вывода|exact output|stdout only)\b", request, re.I)
    )


PYTHON_BLOCK = re.compile(r"(?ims)^[ \t]*\x60{3}(?:python|py)[ \t]*\r?\n(.*?)^[ \t]*\x60{3}[ \t]*\r?$")


def stdout_only(request: str) -> bool:
    """Limit verbatim delivery to an explicit single snippet and output-only instruction."""
    blocks = list(PYTHON_BLOCK.finditer(request))
    if len(blocks) != 1 or request[blocks[0].end():].strip():
        return False
    prompt = request[:blocks[0].start()]
    return bool(re.search(r"\brun_python\b", prompt, re.I) and re.search(
        r"\b(?:только точный вывод|only (?:the )?exact output|stdout only)\b", prompt, re.I))


def asks_previous_python_number(request: str) -> bool:
    """Read-only history query, never a request to execute code."""
    return bool(re.fullmatch(
        r"(?:не вызывай инструменты[.!]\s*)?(?:какое число|что) (?:вывел|вернул) "
        r"последний (?:успешно выполненный )?(?:код python|python-скрипт|run_python)"
        r"(?: в этом (?:диалоге|чате))?\s*\?(?:\s*(?:ответь )?только (?:целым )?числом[.!]?)?",
        request.strip(), re.I,
    ))


def source_digest(code: str) -> str:
    return hashlib.sha256(code.replace("\r\n", "\n").rstrip("\n").encode("utf-8")).hexdigest()


def python_output(results: list[dict]) -> str | None:
    """Only the latest attempt can supply output. Never trust a clipped preview."""
    last = next((item for item in reversed(results) if item.get("tool") == "run_python"), None)
    if not last or last.get("ok") is not True or last.get("truncated"):
        return None
    text = str(last.get("result", "")).replace("\r\n", "\n")
    header, marker, body = text.partition("\n--- stdout ---\n")
    if not marker or "TIMED OUT" in header or header.splitlines()[-1:] != ["returncode: 0"]:
        return None
    # The text format cannot distinguish a printed delimiter from actual stderr.
    if "\n--- stderr ---\n" in body or "[clipped]" in body:
        return None
    return body.removesuffix("\n") or None


def citation_evidence(record: dict, results: list[dict]) -> str:
    """Keep page text and numeric stdout separate from generated summaries."""
    events = [r for r in results if r.get("task_index") == record["index"]]
    if not events or record["status"] != "COMPLETED" or not all(e.get("ok") for e in events):
        return record["result"]
    if record["agent"] == "research" and all(e["tool"] in ("web_search", "web_fetch") for e in events):
        pages = [e["result"] for e in events if e["tool"] == "web_fetch"]
        if pages and all("EXTRACTED_TEXT_BEGIN\n" in page for page in pages):
            return "Use only the fetched page text for cited facts:\n" + "\n".join(pages)
    if record["agent"] == "code" and len(events) == 1:
        number = python_output(events)
        if number and re.fullmatch(r"-?\d+", number):
            return "Independent local run_python stdout (no URL): " + number
    return record["result"]


def stdout_issue(request: str, answer: str, results: list[dict]) -> tuple[str, str] | None:
    exact = exact_python_output(request)
    if not exact and not (re.search(r"\bstdout\b", request, re.I)
                          and re.search(r"\brun_python\b", request, re.I)):
        return None
    expected = python_output(results)
    if expected is None:
        return "unclear", "Точный вывод Python не подтверждён результатом run_python."
    if exact:
        blocks = PYTHON_BLOCK.findall(request)
        if len(blocks) > 1:
            return "unclear", "Нельзя подтвердить несколько фрагментов одним результатом."
        if len(blocks) == 1:
            last = next(item for item in reversed(results) if item.get("tool") == "run_python")
            if last.get("code_sha256") != source_digest(blocks[0]):
                return "unclear", "Запуск именно указанного фрагмента Python не подтверждён."
        normalized = answer.replace("\r\n", "\n")
        matches = normalized in (expected, expected + "\n")
    else:
        matches = re.search(r"(?<![\w+-])(?<!\d[.,])" + re.escape(expected) + r"(?!\w|[.,]\d)", answer)
    if not matches:
        return "needs_work", "VERDICT: NEEDS_WORK\nThe answer does not match the observed stdout."
    return None


def order_issue(request: str, answer: str, *, evidence: dict | None = None) -> tuple[str, str | None] | None:
    """Check short labelled sequences against unambiguous before/after clauses."""
    if not re.search(r"\b(?:поряд(?:ок|к)\w*|последовательност\w*|order|sequence)\b", request, re.I):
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
    def group(fragment: str) -> set[str]:
        # Resolve conjunctions atomically, never drop an unknown prerequisite.
        terms = re.split(r"\s+(?:и|and)\s+|\s*&\s*", fragment)
        found = [identify(term) for term in terms]
        return {x for x in found if x} if all(found) else set()

    unresolved = False
    for clause in re.split(r"[,.;!?\n]", request):
        parts = re.split(r"\b(до|перед|после|before|after)\b", clause.casefold())
        if len(parts) == 1:
            continue
        if len(parts) != 3 or re.search(r"\b(?:не|not|или|or|если|if)\b", clause, re.I):
            unresolved = True
            continue
        left, right = group(parts[0]), group(parts[2])
        if not left or not right or left & right:
            unresolved = True
            continue
        if parts[1] in ("после", "after"):
            left, right = right, left
        for step in right:
            dependencies[step].update(left)
    if not any(dependencies.values()):
        return None
    if evidence is not None and not unresolved:
        evidence["prerequisites"] = {key: sorted(dependencies[key]) for key in sorted(labels)}

    # A cycle can also occur downstream of several independent first steps.
    pending = set(labels)
    unique = not unresolved
    ordered = []
    while pending:
        ready = sorted(key for key in pending if dependencies[key].isdisjoint(pending))
        if not ready:
            if evidence is not None and not unresolved:
                evidence["blocked_steps"] = sorted(pending)
                evidence["cycle_detected"] = True
            marker = re.search(r"\b(?:при цикле ответь только|if cyclic return only)\s+(ЦИКЛ|CYCLE)\b",
                               request, re.I)
            if marker and not unresolved:
                if answer.strip() == marker[1]:
                    return None
                return "The constraints contain a cycle. No execution order exists.", marker[1]
            if tokens and set(tokens) <= labels:
                return "The constraints contain a cycle. No execution order exists.", None
            return None
        if len(ready) != 1:
            unique = False
        ordered.extend(ready)
        pending.difference_update(ready)

    if evidence is not None and not unresolved:
        evidence["cycle_detected"] = False
    spaced = re.search(r"\b(?:через пробел|space[- ]separated)\b", request, re.I)
    commas = re.search(r"\b(?:через запятую без пробелов|comma-separated without spaces)\b", request, re.I)
    sep = " " if spaced else "," if commas else None
    if not tokens or not set(tokens) <= labels:
        if not sep or not re.search(r"\b(?:только|only)\b", request, re.I):
            return None
    if not sep and not re.fullmatch(r"[\sA-Za-zА-Яа-яЁё,→>\-.*]+", answer):
        return None
    issue = None
    if len(tokens) != len(labels) or set(tokens) != labels:
        issue = "Use each declared step label exactly once."
    else:
        for step in sorted(dependencies):
            for parent in sorted(dependencies[step]):
                if tokens.index(parent) > tokens.index(step):
                    issue = f"Step {parent} must precede {step}."
    if sep and sep.join(tokens) != answer.strip():
        issue = issue or "Use the requested label separator."
    if not issue:
        return None
    return issue, sep.join(ordered) if unique and sep else None
