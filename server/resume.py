"""Section boundaries and evidence selection shared by the ranking and Q&A routes."""

import json
import re
from pathlib import Path

SPEC = json.loads(
    (Path(__file__).resolve().parents[1] / "web/shared/sections.json").read_text()
)
STOP = set(SPEC["stop"].split())
TECH = set(SPEC["tech"].split())
ALIASES = SPEC["aliases"]
ALIAS = re.compile(r"\b(?:" + "|".join(map(re.escape, ALIASES)) + r")\b")
HEAD = re.compile(
    r"^(?:"
    + "|".join(f"(?P<{k}>{v})" for k, v in SPEC["headings"].items())
    + r")(?:\s*[:：|–—]\s*|\s+-\s+|$)",
    re.I,
)
ROLE = re.compile(r"\b(?:" + SPEC["role"] + r")\b", re.I)
UNSAFE = re.compile(r"\b(?:" + SPEC["unsafe"] + r")\b", re.I)
CONTACT = re.compile(
    r"@|https?://|linkedin\.com|github\.com|\+?\d[\d ().-]{7,}\d", re.I
)
DURATION = re.compile(
    r"\b(?:19|20)\d\d\b|\b\d+(?:\.\d+)?\+?\s*(?:years?|yrs?|months?)\b", re.I
)


def terms(text):
    text = ALIAS.sub(lambda m: ALIASES[m[0]], text.lower())
    return list(
        dict.fromkeys(
            t
            for t in re.findall(r"\.net|[^\W_]+(?:[.\-][^\W_]+)*(?:\+\+|#)?", text)
            if t not in STOP
        )
    )


def passages(text):
    section = "Profile"
    header = True
    for page, body in enumerate(text.split("\f"), 1):
        for line in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", body):
            line = " ".join(line.split())
            if not line:
                continue
            title = re.sub(r"^[#*•▪►\-\s]+|[\s*]+$", "", line)
            head = HEAD.match(title)
            kind = section
            if head:
                kind = head.lastgroup
                line = title[head.end() :].strip()
                if not line or kind not in (
                    "Name",
                    "Title",
                    "Designation",
                    "Employer",
                    "Contact",
                    "Location",
                ):
                    section = kind
                if not line:
                    continue
            elif re.fullmatch(r"[A-Z][A-Z &/-]{2,50}:", title) or re.fullmatch(
                r"(?:[A-Z][A-Za-z-]+ ){0,4}[A-Z][a-zA-Z-]+:", title
            ):
                section = title[:-1].title()
                continue
            elif (
                re.match(r"^[A-Z][\w -]{1,44}:\s+\S", title)
                and len(title.split(":", 1)[0].split()) <= 5
            ):
                key, value = title.split(":", 1)
                kind = key.title()
                line = value.strip()
                if section not in ("Profile", "Name", "Contact"):
                    kind = section
                if kind == section:
                    line = title
            elif section in (
                "Profile",
                "Name",
                "Contact",
                "Title",
                "Designation",
                "Employer",
                "Location",
            ):
                kind = "Profile"
                if CONTACT.search(line):
                    kind = "Contact"
                elif len(line.split()) <= 14 and ROLE.search(line):
                    kind = "Title"
                elif (
                    header
                    and page == 1
                    and not TECH.intersection(terms(line))
                    and re.fullmatch(
                        r"[^\W\d_][^\W\d_'.-]*(?:[.\-']?[^\W\d_]*)?(?: [^\W\d_][^\d\W_]*[.\-']?){1,3}",
                        line,
                    )
                    and line.lower() not in ("curriculum vitae", "resume profile")
                    and section in ("Profile", "Name")
                ):
                    kind = "Name"
                elif section != "Name":
                    kind = section
            header = False
            words = line.split()
            for i in range(0, len(words), 65):
                quote = " ".join(words[i : i + 75])
                yield dict(quote=quote, section=kind, page=page, keys=terms(quote))
                if i + 75 >= len(words):
                    break


def usable(row):
    return row["section"] not in SPEC["exclude"] and not UNSAFE.search(row["quote"])


def identity(doc):
    return next(
        (
            r["quote"]
            for r in doc["rows"]
            if r["section"] == "Name"
            and len(r["quote"]) < 90
            and not UNSAFE.search(r["quote"])
        ),
        None,
    )


def scope(docs, question):
    aliases = []
    for d in docs:
        for label in [identity(d), d["name"].split(" · ")[0].replace("_", " ")]:
            if not label:
                continue
            words = label.lower().split()
            if not words:
                continue
            for key in (" ".join(words), words[0]):
                if (
                    len(key) < 2
                    or key in STOP
                    or key in TECH
                    or key in ("resume", "cv", "test", "profile")
                ):
                    continue
                aliases.append((key, d["id"]))
    q = question.lower()
    ids = set()
    for key in sorted(set(k for k, _ in aliases), key=len, reverse=True):
        pattern = r"(?<!\w)" + re.escape(key) + r"(?!\w)"
        if re.search(pattern, q):
            ids.update(i for k, i in aliases if k == key)
            q = re.sub(pattern, " ", q)
    return [d for d in docs if not ids or d["id"] in ids], q


# These are document attributes, not a catalogue of possible questions.
# Every attribute (including custom labels) is searched by the same algorithm.
def facets(row):
    sec = row["section"]
    labels = [sec, *SPEC["facets"].get(sec, [])]
    quote = row["quote"]
    if sec in ("Title", "Designation", "Experience", "Employer", "Profile"):
        if ROLE.search(quote):
            labels.append("Title")
        if re.search(r"\s(?:at|@|with)\s|[|]|\b(?:inc|ltd|corp)\b", quote, re.I) and (
            ROLE.search(quote) or DURATION.search(quote)
        ):
            labels.append("Employer")
    if sec in SPEC["professional"] or sec in ("Summary", "Profile"):
        if set(row["keys"]) & TECH:
            labels.append("Skills")
        if re.search(
            r"\d+%|\b(?:won|awarded|honored|ranked|reduced|improved|increased)\b",
            quote,
            re.I,
        ):
            labels.append("Achievements")
        if re.search(r"\b(?:years?|months?)\b.{0,30}\bexperience\b", quote, re.I):
            labels.append("Experience")
    return list(dict.fromkeys(labels))


def words(value):
    return " ".join(re.findall(r"[\w-]+", value.lower()))


def topics(text, docs):
    query = " " + words(text) + " "
    short = (
        " "
        + " ".join(w for w in query.split() if w not in SPEC["auxiliaries"].split())
        + " "
    )
    labels = {r["section"] for d in docs for r in d["rows"]}
    choices = []
    for label in set(SPEC["concepts"]) | labels:
        for key in {label.lower(), *SPEC["concepts"].get(label, "").split("|")}:
            if key:
                for word in (key, key + "s"):
                    if " " + word + " " in query or (
                        " " in word and " " + word + " " in short
                    ):
                        choices.append((word, label))
    fields = []
    for word, label in sorted(choices, key=lambda p: (-len(p[0]), p[1])):
        if " " + word + " " in query or (" " in word and " " + word + " " in short):
            fields.append(label)
            query = query.replace(" " + word + " ", " ")
            short = short.replace(" " + word + " ", " ")
    fields = list(dict.fromkeys(fields))
    if "Summary" in fields and len(fields) > 1:
        fields.remove("Summary")
    return fields
