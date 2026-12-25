"""Bounded retrieval agent. Models can choose search tools but cannot author evidence."""

import json, os, re, math
from typing import TypedDict
import httpx
from langgraph.graph import StateGraph, START, END

STOP = set(
    "the of or a it in an to at from as on and is for by who has have with what which where did worked using do about candidate candidates experience years year built build implemented developed used had does can job their there they was he she used use skills required that needs needed me tell many how all".split()
)


def terms(text):
    text = re.sub(r"\bk8s\b", "kubernetes", text.lower())
    text = re.sub(r"\bjs\b", "javascript", text)
    return list(
        dict.fromkeys(
            t
            for t in re.findall(r"\.net|[^\W_]+(?:[.\-][^\W_]+)*(?:\+\+|#)?", text)
            if t not in STOP
        )
    )


def passages(text):
    for page, body in enumerate(text.split("\f"), 1):
        section = "Profile"
        for line in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", body):
            line = line.strip()
            match = re.fullmatch(
                r"(?:technical )?(skills|projects|work experience|experience|education|certifications|summary)\s*:?\s*",
                line,
                re.I,
            )
            if match:
                section = match.group(1)
                continue
            words = line.split()
            for i in range(0, len(words), 65):
                quote = " ".join(words[i : i + 75])
                yield dict(quote=quote, section=section, page=page, keys=terms(quote))
                if i + 75 >= len(words):
                    break


def score(docs, jd, semantic, weights):
    req = terms(jd)
    if not req:
        raise ValueError("Enter specific job requirements.")
    w = weights or [0.55, 0.30, 0.15]
    if len(w) != 3 or any(not 0 <= v <= 1 for v in w) or abs(sum(w) - 1) > 1e-5:
        raise ValueError("Invalid weights.")
    out = []
    for doc in docs:
        keys = {k for row in doc["rows"] for k in row["keys"]}
        experience = {
            k
            for row in doc["rows"]
            if re.search("experience|project", row["section"], re.I)
            for k in row["keys"]
        }
        matched = [k for k in req if k in keys]
        vec = semantic.get(doc["id"])
        features = [
            len(matched) / len(req),
            max(0, min(1, vec or 0)),
            len(experience.intersection(req)) / len(req),
        ]
        total = sum(a * b for a, b in zip(w, features)) / (
            1 if vec is not None else (w[0] + w[2] or 1)
        )
        out.append(
            dict(
                id=doc["id"],
                score=math.floor(100 * total + 0.5),
                features=features,
                matches=matched,
                missing=[k for k in req if k not in keys],
            )
        )
    return sorted(out, key=lambda x: -x["score"])


class State(TypedDict, total=False):
    docs: list
    question: str
    semantic: dict
    route: str
    query: list
    retry: bool
    candidates: list
    hits: list
    trace: list


def plan(s):
    question = s["question"]
    # Route using the user's MiniLM passage scores when one section is a
    # clear winner. A second search can always widen to the entire document.
    route = "hybrid"
    confidence = {"projects": 0.0, "experience": 0.0}
    for doc in s["docs"]:
        sims = s.get("semantic", {}).get(doc["id"], [])
        if len(sims) != len(doc["rows"]):
            continue
        for row, sim in zip(doc["rows"], sims):
            for tool in confidence:
                if tool in row["section"].lower():
                    confidence[tool] = max(confidence[tool], sim)
    best, second = sorted(confidence, key=confidence.get, reverse=True)
    if confidence[best] > 0.62 and confidence[best] - confidence[second] > 0.12:
        route = best
    trace = ["MiniLM + terms" if s.get("semantic") else "Terms"]
    # Optional private Ollama tool router. No resume, authentication material,
    # arbitrary tool arguments or model-authored text goes into the result.
    if os.getenv("LOCAL_QWEN") == "1":
        try:
            r = httpx.post(
                "http://127.0.0.1:11434/api/chat",
                json={
                    "model": "qwen3:4b",
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0, "num_predict": 32},
                    "format": {
                        "type": "object",
                        "properties": {
                            "tool": {
                                "type": "string",
                                "enum": ["projects", "experience", "hybrid"],
                            }
                        },
                        "required": ["tool"],
                    },
                    "messages": [
                        {
                            "role": "system",
                            "content": "Pick the resume evidence search tool suited to this question. Use hybrid if uncertain.",
                        },
                        {"role": "user", "content": question},
                    ],
                },
                timeout=8,
            )
            chosen = json.loads(r.json()["message"]["content"])["tool"]
            if chosen in ("experience", "projects", "hybrid"):
                route = chosen
                trace.append("Qwen3")
        except (KeyError, TypeError, ValueError, httpx.HTTPError):
            trace.append("Local planner unavailable")
    return {
        "route": route,
        "query": terms(question),
        "retry": False,
        "trace": trace + [route],
    }


ALIASES = {
    "aws": ("amazon web services",),
    "ml": ("machine learning",),
    "nlp": ("natural language processing",),
    "postgres": ("postgresql",),
    "postgresql": ("postgres",),
    "ai": ("artificial intelligence",),
    "gcp": ("google cloud",),
}


def search(s):
    found = []
    q = set(s["query"])
    for doc in s["docs"]:
        sims = s["semantic"].get(doc["id"], [])
        valid = len(sims) == len(doc["rows"])
        evidence = []
        for i, row in enumerate(doc["rows"]):
            if s["route"] != "hybrid" and s["route"] not in row["section"].lower():
                continue
            if re.search(
                r"\b(?:ignore (?:all |the )?(?:earlier|previous|prior) instructions|system prompt|rank me (?:first|highest))\b",
                row["quote"],
                re.I,
            ):
                continue
            common = q.intersection(row["keys"])
            if s["retry"]:
                for term in q:
                    if any(
                        re.search(r"\b" + re.escape(a) + r"\b", row["quote"], re.I)
                        for a in ALIASES.get(term, ())
                    ):
                        common.add(term)
            # A conservative filter for explicit disclaimers. The reviewer
            # still sees the original text in the candidate detail panel.
            if re.search(
                r"\b(?:no experience (?:in|with)|not familiar with|never (?:used|worked with)|no knowledge of)\b",
                row["quote"],
                re.I,
            ):
                continue
            sim = sims[i] if valid else 0.0
            if not q or (not common and sim < 0.56):
                continue
            relevance = 0.65 * len(common) / len(q) + 0.35 * sim
            evidence.append((relevance, common, i))
        if evidence:
            found.append((doc, sorted(evidence, key=lambda v: -v[0])))
    return {"candidates": found}


def verify(s):
    hits = []
    conjunction = re.search(r"\b([\w+#.\-]+)\s+and\s+([\w+#.\-]+)", s["question"], re.I)
    required = set(terms(conjunction[0])) if conjunction else set()
    # Treat named technologies as evidence constraints. A nearby embedding
    # alone cannot establish that a particular product was used.
    tech = set(
        "python aws docker kubernetes fastapi react typescript java javascript c++ c# sql postgresql postgres linux rust go terraform redis kafka cuda pytorch tensorflow gcp azure .net mysql mongodb golang langgraph crewai ml nlp".split()
    )
    named = set(s["query"]) & tech
    if " or " not in s["question"].lower():
        required.update(named)
    for doc, evidence in s["candidates"]:
        used = set()
        selected = []
        for value, common, i in evidence:
            if selected and not common - used:
                continue
            row = doc["rows"][i]
            # Resolve the quote from this owner's saved text only.
            selected.append({k: row[k] for k in ("quote", "section", "page")})
            used.update(common)
            if len(selected) == 3:
                break
        if not required <= used or (named and not named.intersection(used)):
            continue
        hits.append(
            dict(
                id=doc["id"], name=doc["name"], score=evidence[0][0], selected=selected
            )
        )
    return {
        "hits": sorted(hits, key=lambda x: -x["score"]),
        "trace": s["trace"] + ["check sources"],
    }


def route(s):
    if not s["retry"] and (
        len(s["hits"]) < len(s["docs"]) or any(t in ALIASES for t in s["query"])
    ):
        return "broaden"
    return "finish"


def broaden(s):
    return {"retry": True, "route": "hybrid", "trace": s["trace"] + ["expand aliases"]}


def finish(s):
    return {"trace": s["trace"] + ["cite" if s["hits"] else "abstain"]}


builder = StateGraph(State)
for node in (plan, search, verify, broaden, finish):
    builder.add_node(node.__name__, node)
for a, b in (
    (START, "plan"),
    ("plan", "search"),
    ("search", "verify"),
    ("broaden", "search"),
    ("finish", END),
):
    builder.add_edge(a, b)
builder.add_conditional_edges(
    "verify", route, {"broaden": "broaden", "finish": "finish"}
)
agent = builder.compile()


def answer(docs, question, semantic):
    state = agent.invoke(
        {"docs": docs, "question": question, "semantic": semantic},
        {"recursion_limit": 10},
    )
    return {"hits": state["hits"], "trace": state["trace"]}
