import json
import re
import os
from time import perf_counter
from typing import List, Dict, Tuple, Optional
import streamlit as st
import fitz
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    st.error(
        "Missing `sentence-transformers`. Install: pip install sentence-transformers"
    )
    raise

try:
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    st.error("Missing `scikit-learn`. Install: pip install scikit-learn")
    raise

try:
    from thefuzz import fuzz
except Exception:
    st.error("Missing `thefuzz`. Install: pip install thefuzz[speedup]")
    raise

USE_OLLAMA = True
try:
    from ollama import Client as OllamaClient
except Exception:
    USE_OLLAMA = False

EMBED_MODEL_NAME = os.environ.get("RANKER_MODEL", "all-MiniLM-L6-v2")
DEFAULT_CHUNK_TOKENS = 220
DEFAULT_CHUNK_OVERLAP_TOKENS = 40
DEFAULT_TOP_K = 5
OLLAMA_MODEL = "llama3.2:1b"
LLM_ATS_TOP_K = 6
LLM_CHAT_TOP_K = 5

CANONICAL_SECTIONS = {
    "skills": [
        "skills",
        "technical skills",
        "skill set",
        "core skills",
        "competencies",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history",
    ],
    "education": [
        "education",
        "educational background",
        "academic background",
        "qualifications",
    ],
    "projects": [
        "projects",
        "personal projects",
        "academic projects",
        "selected projects",
    ],
    "summary": ["summary", "profile", "professional summary", "about me", "overview"],
}

FUZZY_THRESHOLD = 65

def extract_text_from_pdf(uploaded_file) -> str:
    raw = uploaded_file.getvalue()
    if not raw or len(raw)>8*1024*1024 or b"%PDF-" not in raw[:1024]:
        raise ValueError("Invalid or oversized PDF")
    with fitz.open(stream=raw, filetype="pdf") as doc:
        if doc.needs_pass or not 1 <= len(doc) <= 25:
            raise ValueError("Expected 1–25 readable pages")
        text = "\n".join(page.get_text(sort=True) for page in doc)
    if not text.strip() or len(text)>100000:
        raise ValueError("No readable text or too much content")
    return text

def extract_text_from_uploaded(uploaded_file) -> str:
    if uploaded_file.type == "text/plain" or uploaded_file.name.lower().endswith(".txt"):
        content = uploaded_file.getvalue()
        if isinstance(content, bytes):
            return content.decode("utf-8", errors="ignore")
        return content
    return extract_text_from_pdf(uploaded_file)


def extract_name(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:8]:
        if "@" in ln or any(ch.isdigit() for ch in ln):
            continue
        if 1 <= len(ln.split()) <= 6:
            low = ln.lower()
            if any(
                k in low
                for k in [
                    "experience",
                    "education",
                    "skills",
                    "contact",
                    "profile",
                    "summary",
                ]
            ):
                continue
            return ln
    return "Unknown Candidate"

def token_chunk_text(
    text: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> List[str]:
    if not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("Overlap must be non-negative and smaller than chunk size")
    tokens = text.split()
    if not tokens:
        return []
    if len(tokens) <= chunk_tokens:
        return [" ".join(tokens)]
    chunks = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + chunk_tokens, n)
        chunks.append(" ".join(tokens[start:end]))
        if end >= n:
            break
        start = max(0, end - overlap_tokens)
    return chunks

@st.cache_resource(show_spinner=False)
def load_embedding_model(name=EMBED_MODEL_NAME):
    return SentenceTransformer(name)


class LazyEncoder:
    def __getattr__(self, attr):
        return getattr(load_embedding_model(), attr)

model = LazyEncoder()

def replace_uploads(state, jd_text, resumes):
    if not jd_text.strip() or not resumes or not all(t.strip() for _, t in resumes):
        raise ValueError("Missing readable documents")
    for key in ("semantic_scored","rag_index","analyses","built_with","timings"):
        state.pop(key, None)
    state.update(jd_text=jd_text, resumes=resumes)

def record(stage, started):
    timings=st.session_state.setdefault("timings", {})
    timings[stage]=(timings.get(stage, [])+[(perf_counter()-started)*1000])[-100:]

def build_rag_index(
    resumes: List[Tuple[str, str]], chunk_tokens: int, overlap_tokens: int, top_k: int
):
    chunks = []
    meta = []
    for cid, (fname, text) in enumerate(resumes):
        name = extract_name(text)
        pieces = token_chunk_text(text, chunk_tokens, overlap_tokens)
        for i, p in enumerate(pieces):
            chunks.append(p)
            meta.append(
                {"candidate_name": name, "filename": fname, "candidate_id": str(cid), "chunk_id": f"{cid}__{i}"}
            )
    if not chunks:
        return {
            "embeddings": np.zeros((0, model.get_sentence_embedding_dimension())),
            "chunks": [],
            "meta": meta,
            "nn": None,
        }
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    nn = NearestNeighbors(n_neighbors=min(top_k, len(embeddings)), metric="cosine")
    nn.fit(embeddings)
    return {"embeddings": embeddings, "chunks": chunks, "meta": meta, "nn": nn}


def retrieve_topk(
    query: str, index: Dict, top_k: int = 5, candidate_filter: Optional[str] = None
):
    if index["nn"] is None or len(index["chunks"]) == 0:
        return []
    selected = [i for i, m in enumerate(index["meta"])
                if candidate_filter is None or m["candidate_id"] == candidate_filter]
    if not selected or top_k <= 0 or not query.strip():
        return []
    q = model.encode([query], convert_to_numpy=True)
    sims = cosine_similarity(q,index["embeddings"][selected])[0]
    return [dict(index["meta"][selected[i]], score=float(sims[i]),
                 chunk_text=index["chunks"][selected[i]])
            for i in np.argsort(-sims,kind="stable")[:top_k]]

def get_ollama_client():
    if not USE_OLLAMA:
        return None
    try:
        return OllamaClient(host="http://127.0.0.1:11434", timeout=45)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def cached_ollama_client():
    return get_ollama_client()


def extract_ollama_content(resp) -> Optional[str]:
    if resp is None:
        return None
    if isinstance(resp, dict):
        if (
            "message" in resp
            and isinstance(resp["message"], dict)
            and "content" in resp["message"]
        ):
            return resp["message"]["content"]
        if "choices" in resp and resp["choices"]:
            c = resp["choices"][0]
            if (
                isinstance(c, dict)
                and "message" in c
                and isinstance(c["message"], dict)
                and "content" in c["message"]
            ):
                return c["message"]["content"]
    try:
        return str(resp.get("message", {}).get("content", ""))
    except Exception:
        return None

def best_heading_match(line: str) -> Optional[str]:
    line_clean = re.sub(r"[:\-\–\—]+$", "", line.strip().lower())
    best_score = 0
    best_key = None
    for key, variants in CANONICAL_SECTIONS.items():
        for v in variants:
            score = fuzz.token_set_ratio(line_clean, v.lower())
            if score > best_score:
                best_score = score
                best_key = key
    if best_score >= FUZZY_THRESHOLD:
        return best_key
    return None


def extract_sections_with_fuzzy_matching(text: str) -> Dict[str, str]:
    lines = [ln.rstrip() for ln in text.splitlines()]
    sections = {k: "" for k in CANONICAL_SECTIONS.keys()}
    current = None
    for ln in lines:
        if not ln.strip():
            continue
        match = best_heading_match(ln)
        if match:
            current = match
            continue
        if current:
            sections[current] += ln + "\n"
    if all(not v.strip() for v in sections.values()):
        sections["summary"] = text
    for k in sections:
        sections[k] = " ".join(sections[k].split()).strip()
    return sections

def semantic_similarity_pct(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    try:
        emb_a = model.encode([a], convert_to_numpy=True)
        emb_b = model.encode([b], convert_to_numpy=True)
        sim = cosine_similarity(emb_a, emb_b)[0][0]  # -1..1
        pct = max(0.0, min(1.0, (sim + 1) / 2.0)) * 100.0
        return round(float(pct), 2)
    except Exception:
        return 0.0


def token_overlap_pct(a: str, b: str) -> float:
    a_tokens = set(re.findall(r"\b\w+\b", a.lower()))
    b_tokens = set(re.findall(r"\b\w+\b", b.lower()))
    if not a_tokens:
        return 0.0
    inter = len(a_tokens & b_tokens)
    pct = 100.0 * inter / len(a_tokens)
    return round(pct, 2)


def section_match_scores(jd_text: str, resume_text: str) -> Dict[str, float]:
    jd_sections = extract_sections_with_fuzzy_matching(jd_text)
    resume_sections = extract_sections_with_fuzzy_matching(resume_text)
    results = {}
    for sec in CANONICAL_SECTIONS.keys():
        jd_sec = (
            jd_sections.get(sec, "") or jd_text
        )
        res_sec = resume_sections.get(sec, "") or resume_text
        sem = semantic_similarity_pct(jd_sec, res_sec)
        tok = token_overlap_pct(jd_sec, res_sec)
        final = round((sem + tok) / 2.0, 2)
        results[sec] = final
    vals = list(results.values())
    results["overall"] = round(sum(vals) / max(1, len(vals)), 2)
    return results


ACTION_VERBS = {
    "led",
    "designed",
    "implemented",
    "developed",
    "built",
    "improved",
    "reduced",
    "increased",
    "optimized",
    "created",
    "managed",
    "launched",
    "spearheaded",
    "organized",
}


def heuristic_ats(resume_text: str, jd_text: str) -> Dict:
    words = re.findall(r"[A-Za-z0-9\+#\.\-]+", resume_text.lower())
    num_words = len(words)
    has_email = bool(
        re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", resume_text)
    )
    has_phone = bool(
        re.search(
            r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4,6}", resume_text
        )
    )
    has_table = bool(re.search(r"\|.+\|", resume_text))
    verb_hits = sum(
        1
        for v in ACTION_VERBS
        if re.search(r"\b" + re.escape(v) + r"\b", resume_text, re.I)
    )
    issues = []
    recs = []
    if not has_email:
        issues.append("Missing email")
        recs.append("Add a professional email.")
    if not has_phone:
        issues.append("Missing phone")
        recs.append("Add a contact number.")
    if has_table:
        issues.append("Table-like content (may break ATS)")
        recs.append("Replace tables with bullets.")
    if num_words < 150:
        issues.append("Very short resume")
        recs.append("Add detailed responsibilities and metrics.")
    if verb_hits < 2:
        recs.append("Use more action verbs (led, implemented, improved).")

    section_scores = section_match_scores(jd_text, resume_text)

    base = section_scores.get("overall", 0.0)
    score = base
    if not has_email:
        score -= 8
    if not has_phone:
        score -= 6
    if has_table:
        score -= 8
    if num_words < 150:
        score -= 6
    score = max(0.0, min(100.0, round(score, 2)))

    return {
        "ats_score": score,
        "issues": issues,
        "recommendations": recs,
        "section_scores": section_scores,
    }


def llm_evaluate_ats(
    candidate_name: str,
    candidate_id: str,
    resume_text: str,
    jd_text: str,
    rag_index: Dict,
    top_k: int = LLM_ATS_TOP_K,
) -> Optional[Dict]:
    client = cached_ollama_client()
    if client is None:
        return None
    retrieved = retrieve_topk(
        jd_text, rag_index, top_k=top_k, candidate_filter=candidate_id
    )
    if not retrieved:
        context_text = resume_text[:3000]
    else:
        parts = []
        for r in retrieved:
            parts.append(
                f"[{r['candidate_name']} | {r['filename']} | {r['score']:.3f}]\n{r['chunk_text']}"
            )
        context_text = "\n\n---\n\n".join(parts)
        if len(context_text) > 3500:
            context_text = context_text[:3500] + "\n\n[TRUNCATED]"

    system = (
        "You are an assistant that evaluates a resume against a job description for ATS compatibility and section-wise match. "
        "Output ONLY valid JSON with keys: issues (list), recommendations (list), "
        "short_summary (1-3 sentence). No other text."
    )
    user_prompt = f"Job Description:\n{jd_text[:3000]}\n\nResume context for {candidate_name}:\n{context_text}\n\nTask: produce the JSON."
    try:
        resp = client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            options={"num_predict": 512, "temperature": 0.0},
        )
        content = extract_ollama_content(resp)
        if not content:
            return None
        content_clean = content.strip()
        content_clean = re.sub(r"^```json\s*|\s*```$", "", content_clean, flags=re.I)
        first = content_clean.find("{")
        last = content_clean.rfind("}")
        if first != -1 and last != -1:
            content_clean = content_clean[first : last + 1]
        parsed = json.loads(content_clean)
        ss = section_match_scores(jd_text, resume_text)
        parsed["ats_score"] = ss.get("overall", 0.0)
        for k in ["skills", "experience", "education", "projects", "summary"]:
            ss.setdefault(k, 0.0)
        parsed["section_scores"] = {
            k: float(ss[k])
            for k in ["skills", "experience", "education", "projects", "summary"]
        }
        parsed["issues"] = parsed.get("issues", []) or []
        parsed["recommendations"] = parsed.get("recommendations", []) or []
        parsed["short_summary"] = str(parsed.get("short_summary", ""))
        return parsed
    except Exception:
        return None


def llm_generate_answer(
    question: str, retrieved: List[Dict], model_name: str = OLLAMA_MODEL
) -> str:
    client = cached_ollama_client()
    if client is None:
        return "LLM not available."
    if not retrieved:
        return "No relevant context found."
    context_parts = []
    for r in retrieved:
        context_parts.append(
            f"[{r['candidate_name']} | {r['filename']} | {r['score']:.3f}]\n{r['chunk_text']}"
        )
    context = "\n\n---\n\n".join(context_parts)
    if len(context) > 3500:
        context = context[:3500] + "\n\n[TRUNCATED]"
    system = "You are an assistant that answers questions about candidates using only the context. If not present, say 'I don't know'."
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer concisely and cite candidate names."
    try:
        resp = client.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            options={"num_predict": 512, "temperature": 0.0},
        )
        return extract_ollama_content(resp) or "No answer"
    except Exception:
        return extractive_answer(question, retrieved)


def extractive_answer(question: str, retrieved: List[Dict]) -> str:
    if not retrieved:
        return "No retrieved passages."
    lines = []
    for r in retrieved:
        snippet = r["chunk_text"][:400].replace("\n", " ")
        lines.append(f"{r['candidate_name']} ({r['score']:.3f}): {snippet}")
    return "Extractive results:\n" + "\n".join(lines)


def candidate_options(index):
    return {m["candidate_id"]: f'{m["candidate_name"]} · {m["filename"]} (#{int(m["candidate_id"])+1})'
            for m in index["meta"]}

def score_resumes_against_jd(jd_text: str, resumes: List[Tuple[str, str]]) -> List[Dict]:
    jd_emb = model.encode([jd_text], convert_to_numpy=True, show_progress_bar=False)
    results: List[Dict] = []
    for cid, (fname, txt) in enumerate(resumes):
        emb = model.encode([txt], convert_to_numpy=True, show_progress_bar=False)
        sem_sim = float(cosine_similarity(jd_emb, emb)[0][0])
        results.append(
            {
                "filename": fname,
                "name": extract_name(txt),
                "semantic_score": sem_sim,
                "section_scores": section_match_scores(jd_text, txt),
                "text": txt,
            }
        )
    return sorted(results, key=lambda item: item["semantic_score"], reverse=True)


def run_ats_evaluation(jd_text: str, resumes: List[Tuple[str, str]], rag_index: Optional[Dict], use_llm: bool) -> List[Dict]:
    client_ok = use_llm and USE_OLLAMA and cached_ollama_client() is not None and rag_index is not None
    evaluations: List[Dict] = []

    for cid, (fname, txt) in enumerate(resumes):
        name = extract_name(txt)
        llm_result = None
        if client_ok:
            llm_result = llm_evaluate_ats(name, str(cid), txt, jd_text, rag_index, top_k=LLM_ATS_TOP_K)

        if llm_result:
            evaluations.append(
                {
                    "candidate_id": cid, "filename": fname,
                    "name": name,
                    "ats_score": round(llm_result.get("ats_score", 0.0), 2),
                    "issues": llm_result.get("issues", []),
                    "recommendations": llm_result.get("recommendations", []),
                    "section_scores": llm_result.get("section_scores", {}),
                    "short_summary": llm_result.get("short_summary", ""),
                    "method": "llm",
                }
            )
        else:
            h = heuristic_ats(txt, jd_text)
            evaluations.append(
                {
                    "candidate_id": cid, "filename": fname,
                    "name": name,
                    "ats_score": h["ats_score"],
                    "issues": h["issues"],
                    "recommendations": h["recommendations"],
                    "section_scores": h["section_scores"],
                    "short_summary": "",
                    "method": "heuristic",
                }
            )

    return sorted(evaluations, key=lambda item: item["ats_score"], reverse=True)


def render_sidebar() -> Dict[str, object]:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Core Settings")
    chunk_tokens = st.sidebar.slider("Chunk tokens (approx words)", 100, 600, DEFAULT_CHUNK_TOKENS, step=20)
    overlap_tokens = st.sidebar.slider("Chunk overlap (tokens)", 0, min(200,chunk_tokens-10), DEFAULT_CHUNK_OVERLAP_TOKENS, step=10)
    top_k_chat = st.sidebar.slider("Retriever top_k (chat)", 1, 12, DEFAULT_TOP_K)
    use_llm_for_ats = st.sidebar.checkbox("Use Ollama for ATS (if available)", value=True)
    show_debug = st.sidebar.checkbox("Show debug info", value=False)
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Fuzzy heading matching threshold: {FUZZY_THRESHOLD}")

    return {
        "chunk_tokens": chunk_tokens,
        "overlap_tokens": overlap_tokens,
        "top_k_chat": top_k_chat,
        "use_llm_for_ats": use_llm_for_ats,
        "show_debug": show_debug,
    }


def render_upload_page() -> None:
    st.header("Upload Job Description & Resumes")
    jd_file = st.file_uploader("Job Description (PDF or TXT)", type=["pdf", "txt"], key="jd_upload")
    resume_files = st.file_uploader(
        "Candidate Resumes (PDF) — multiple",
        type=["pdf"],
        accept_multiple_files=True,
        key="res_upload",
    )

    if st.button("Save uploads to session"):
        if jd_file is None:
            st.error("Please upload a Job Description.")
            return
        if not resume_files:
            st.error("Please upload at least one resume.")
            return

        started=perf_counter()
        try:
            if len(resume_files)>40 or sum(f.size for f in resume_files)+jd_file.size>40*1024*1024:
                raise ValueError("Too many uploads")
            jd_text=extract_text_from_uploaded(jd_file)
            resumes=[(f.name,extract_text_from_uploaded(f)) for f in resume_files]
            replace_uploads(st.session_state,jd_text,resumes)
            record("PDF parsing",started)
        except Exception:
            st.error("Save failed. Check text, file sizes and page limits. Previous review unchanged.")
            return

        st.success(f"Saved {len(resumes)} resumes and JD to session. Now go to 'Ranking'.")


def render_ranking_page(settings: Dict[str, object]) -> None:
    st.header("Ranking — Semantic match & Build RAG index")
    if "jd_text" not in st.session_state or "resumes" not in st.session_state:
        st.info("No uploads found in session. Please upload files on the 'Upload' page and click Save.")
        return

    jd_text = st.session_state["jd_text"]
    resumes = st.session_state["resumes"]

    with st.expander("Job Description (preview)"):
        st.write(jd_text[:4000])

    if st.button("Run ranking & build index"):
        with st.spinner("Computing embeddings & ranking..."):
            start=perf_counter()
            scored=score_resumes_against_jd(jd_text,resumes)
            record("Ranking",start)
            start=perf_counter()
            st.session_state["rag_index"] = build_rag_index(
                resumes,
                settings["chunk_tokens"],
                settings["overlap_tokens"],
                max(LLM_ATS_TOP_K, settings["top_k_chat"], DEFAULT_TOP_K),
            )
            record("Indexing",start)
            st.session_state["semantic_scored"]=scored
            st.session_state.pop("analyses",None)
            st.session_state["built_with"]=(settings["chunk_tokens"],settings["overlap_tokens"])
        st.success("Ranking & RAG index built. Move to 'ATS Insights' or 'Chatbot'.")

    if "semantic_scored" in st.session_state:
        st.subheader("Top semantic matches")
        for idx, scored in enumerate(st.session_state["semantic_scored"], start=1):
            cols = st.columns([1, 1, 4, 2])
            cols[0].write(f"**{idx}**")
            cols[1].metric("Score", f"{scored['semantic_score']:.3f}")
            cols[2].markdown(f"**{scored['name']}** — `{scored['filename']}`")
            cols[3].write(f"Overall section match: {scored['section_scores'].get('overall', 0):.1f}%")
            with st.expander("Preview / section scores"):
                st.markdown("**Section-wise scores (0-100%)**")
                st.json(scored.get("section_scores", {}))
                st.markdown("Resume preview")
                st.write(scored["text"][:3000])


def render_chatbot_page(settings: Dict[str, object]) -> None:
    st.header("RAG Chatbot — Ask about candidates")
    if "rag_index" not in st.session_state:
        st.info("Build RAG index first on the 'Ranking' page.")
        return

    rag_index = st.session_state["rag_index"]
    labels = candidate_options(rag_index)
    candidate_choice = st.selectbox("Filter to candidate (optional)",["All candidates",*labels],
                                    format_func=lambda k: labels.get(k,k))

    question = st.text_input("Enter your question (e.g., 'Who has Docker experience?')")

    if st.button("Ask"):
        if not question.strip():
            st.warning("Enter a question.")
            return

        candidate_filter = None if candidate_choice == "All candidates" else candidate_choice
        start=perf_counter()
        retrieved = retrieve_topk(
            question,
            rag_index,
            top_k=settings["top_k_chat"],
            candidate_filter=candidate_filter,
        )

        record("Retrieval",start)
        start=perf_counter()
        if USE_OLLAMA and cached_ollama_client() is not None:
            answer = llm_generate_answer(question, retrieved)
        else:
            answer = extractive_answer(question, retrieved)

        record("Answer",start)
        st.markdown("### Answer")
        st.write(answer)
        st.markdown("### Retrieved Evidence")
        if not retrieved:
            st.info("No relevant evidence found.")
        for r in retrieved:
            with st.expander(f"{r['candidate_name']} — {r['filename']} | score {r['score']:.3f}"):
                st.text(r["chunk_text"][:1200])


def render_ats_insights_page(settings: Dict[str, object]) -> None:
    st.header("ATS Insights — LLM preferred, heuristic fallback")
    if "resumes" not in st.session_state or "jd_text" not in st.session_state:
        st.info("Upload and save resumes on 'Upload' and build index on 'Ranking' first.")
        return

    jd_text = st.session_state["jd_text"]
    resumes = st.session_state["resumes"]
    rag_index = st.session_state.get("rag_index")

    if st.button("Run ATS evaluation for all resumes (LLM if enabled)"):
        with st.spinner("Evaluating..."):
            st.session_state["analyses"] = run_ats_evaluation(jd_text, resumes, rag_index, settings["use_llm_for_ats"])
        st.success("ATS evaluation complete. Scroll below for results.")

    if "analyses" in st.session_state:
        st.subheader("ATS Results")
        for idx, analysis in enumerate(st.session_state["analyses"], start=1):
            cols = st.columns([1, 1, 2])
            cols[0].metric("Rank", f"{idx}")
            cols[1].metric("ATS Score", f"{analysis['ats_score']:.1f}")
            cols[2].markdown(f"**{analysis['name']}** — `{analysis['filename']}`")
            with st.expander("Details & Recommendations"):
                st.markdown("**Section scores**")
                st.json(analysis.get("section_scores", {}))
                st.markdown("**Issues**")
                if analysis.get("issues"):
                    for issue in analysis["issues"]:
                        st.write(f"- {issue}")
                else:
                    st.write("No major issues detected.")
                st.markdown("**Recommendations**")
                if analysis.get("recommendations"):
                    for recommendation in analysis["recommendations"]:
                        st.write(f"- {recommendation}")
                else:
                    st.write("No recommendations.")
                if analysis.get("short_summary"):
                    st.markdown("**LLM Short summary**")
                    st.write(analysis["short_summary"][:800])
                if st.checkbox("Preview resume",key=f"preview_{idx}"):
                    text_preview = resumes[analysis["candidate_id"]][1]
                    st.code(text_preview[:2000])
    else:
        st.info("No ATS results yet. Click 'Run ATS evaluation' to start.")


def main() -> None:
    st.set_page_config(page_title="Resume_Ranker_Contextual_Chatbot_ATS", layout="wide")
    st.title("Resume Ranker + Contextual Chatbot & ATS")

    page = st.sidebar.radio("Navigate", ["Upload", "Ranking", "Chatbot", "ATS Insights"], index=0)
    settings = render_sidebar()
    if st.session_state.get("built_with") not in (None,(settings["chunk_tokens"],settings["overlap_tokens"])):
        for k in ("rag_index","analyses","built_with"):
            st.session_state.pop(k,None)
        st.info("Chunk settings changed. Rebuild the index under Ranking.")

    if page == "Upload":
        render_upload_page()
    elif page == "Ranking":
        render_ranking_page(settings)
    elif page == "Chatbot":
        render_chatbot_page(settings)
    elif page == "ATS Insights":
        render_ats_insights_page(settings)

    if st.session_state.get("timings"):
        with st.sidebar.expander("Performance · milliseconds"):
            st.table([dict(stage=k,runs=len(v),median=round(float(np.median(v)),1),
                           p95=round(float(np.percentile(v,95)),1))
                      for k,v in st.session_state.timings.items()])
    if settings["show_debug"]:
        st.sidebar.markdown("## Debug Info")
        st.sidebar.write(
            {
                "ollama_installed": USE_OLLAMA,
                "ollama_client": bool(cached_ollama_client()) if USE_OLLAMA else False,
                "session_keys": list(st.session_state.keys()),
            }
        )

    st.markdown("---")
    st.caption(
        "Built with Streamlit • Embeddings: sentence-transformers • Fuzzy headings via thefuzz • Optional LLM: Ollama (local)."
    )


if __name__ == "__main__":
    main()
