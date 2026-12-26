"""Bounded retrieval agent. Models can choose search tools but cannot author evidence."""

import json, os, re, math
from typing import TypedDict
import httpx
from langgraph.graph import StateGraph, START, END

from .resume import (
    passages as passages,
    terms,
    SPEC,
    TECH,
    ALIASES,
    usable,
    scope,
    identity,
    topics,
    facets,
    UNSAFE,
    DURATION,
)


def score(docs, jd, semantic, weights):
    req = terms(jd)
    if not req:
        raise ValueError("Enter specific job requirements.")
    w = weights or [0.55, 0.30, 0.15]
    if len(w) != 3 or any(not 0 <= v <= 1 for v in w) or abs(sum(w) - 1) > 1e-5:
        raise ValueError("Invalid weights.")
    out = []
    for doc in docs:
        keys = {k for row in doc["rows"] if usable(row) for k in row["keys"]}
        experience = {
            k
            for row in doc["rows"]
            if usable(row) and row["section"] in SPEC["professional"]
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
    fields: list
    duration: bool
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
    docs, cleaned = scope(s["docs"], question)
    fields = topics(cleaned, docs)
    query = terms(cleaned)
    duration = "Experience" in fields and not TECH.intersection(query)
    if not query and not fields and re.search("[a-z]", question, re.I):
        fields = ["Summary"]
    if fields:
        route = "hybrid"
        trace.append(" + ".join(fields))
    return {
        "docs": docs,
        "fields": fields,
        "duration": duration,
        "route": route,
        "query": query,
        "retry": False,
        "trace": trace + [route],
    }


def search(s):
    found = []
    fields = s["fields"]
    q = set(s["query"])
    for doc in s["docs"]:
        sims = s["semantic"].get(doc["id"], [])
        valid = len(sims) == len(doc["rows"])
        evidence = []
        for i, row in enumerate(doc["rows"]):
            if s["route"] != "hybrid" and s["route"] not in row["section"].lower():
                continue
            if UNSAFE.search(row["quote"]):
                continue
            labels = facets(row)
            direct = set(fields).intersection(labels)
            overview = "Summary" in fields
            if row["section"] in SPEC["exclude"] and not direct:
                continue
            if fields and not direct and not overview:
                continue
            common = q.intersection(row["keys"])
            sim = sims[i] if valid else 0.0
            if not fields and (not q or (not common and sim < 0.48)):
                continue
            priority = 0.55 if row["section"] in fields else 0.32 if direct else 0
            if common and row["section"] in SPEC["professional"]:
                priority += 0.20
            if s["duration"] and DURATION.search(row["quote"]):
                priority += 0.4
            if re.search(
                r"\b(?:current|latest|present)\b", s["question"], re.I
            ) and re.search(r"\b(?:present|current|now|ongoing)\b", row["quote"], re.I):
                priority += 0.65
            relevance = 0.65 * len(common) / max(len(q), 1) + 0.35 * sim + priority
            evidence.append((relevance, common, i))
        if evidence:
            found.append((doc, sorted(evidence, key=lambda v: -v[0])))
    return {"candidates": found}


def verify(s):
    hits = []
    fields = s["fields"]
    q = set(s["query"])
    named = q & TECH
    required = set()
    if " or " not in s["question"].lower():
        required.update(named)
        if " and " in s["question"].lower() and not fields:
            required.update(q)
    for doc, evidence in s["candidates"]:
        used = set()
        selected = []
        sections = set()

        # Require real textual support for all named technologies, even when
        # the semantic model assigns a high score to a related technology.
        def take(item):
            value, common, i = item
            row = doc["rows"][i]
            if i in selected:
                return
            selected.append(i)
            used.update(common)
            sections.add(row["section"])

        for item in evidence:
            if item[1] - used:
                take(item)
            if len(selected) >= 8:
                break
        if not required <= used or (named and not named.intersection(used)):
            continue
        if s["duration"] or "Summary" in fields:
            for item in evidence:
                if "Experience" in facets(doc["rows"][item[2]]) and DURATION.search(
                    doc["rows"][item[2]]["quote"]
                ):
                    take(item)
                if len(selected) >= 48:
                    break
        if fields and not named:
            for item in evidence:
                if doc["rows"][item[2]]["section"] not in sections:
                    take(item)
                if len(selected) >= 8:
                    break
        for item in evidence:
            if len(selected) >= (8 if fields else 3):
                break
            if named and not item[1] & named:
                continue
            if not fields and selected:
                break
            take(item)
        if not selected:
            continue
        picked = set(selected)
        selected = [i for _, _, i in evidence if i in picked]
        hits.append(
            dict(
                id=doc["id"],
                name=doc["name"],
                person=identity(doc),
                score=evidence[0][0],
                fields=fields,
                duration=s["duration"],
                selected=[
                    {
                        **{k: doc["rows"][i][k] for k in ("quote", "section", "page")},
                        "labels": facets(doc["rows"][i]),
                    }
                    for i in selected
                ],
            )
        )
    return {
        "hits": sorted(hits, key=lambda x: -x["score"]),
        "trace": s["trace"] + ["check sources"],
    }


def route(s):
    if (
        not s["retry"]
        and s["route"] != "hybrid"
        and (len(s["hits"]) < len(s["docs"]) or any(t in ALIASES for t in s["query"]))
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
