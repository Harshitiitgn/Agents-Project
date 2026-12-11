import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

import fitz  # PyMuPDF
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
FAISS_INDEX_PATH = Path(os.getenv("FAISS_INDEX_PATH", BASE_DIR / "Faiss_AP_FT" / "faiss.index"))
PAPER_IDS_PATH = Path(os.getenv("PAPER_IDS_PATH", BASE_DIR / "Faiss_AP_FT" / "paper_ids.npy"))

app = FastAPI(title="Literature Review Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Optional FAISS + SentenceTransformer lazy loader (only when both index + paper_ids exist)
_faiss_bundle = None


def get_faiss_bundle():
    global _faiss_bundle
    if _faiss_bundle is not None:
        return _faiss_bundle
    if FAISS_INDEX_PATH.exists() and PAPER_IDS_PATH.exists():
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-mpnet-base-v2")
        index = faiss.read_index(str(FAISS_INDEX_PATH))
        index.nprobe = 50
        paper_ids = np.load(str(PAPER_IDS_PATH))
        _faiss_bundle = (model, index, paper_ids)
        return _faiss_bundle
    return None


PROVIDER_DEFAULTS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "env": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "env": "OPENROUTER_API_KEY",
    },
    "huggingface": {
        "base_url": "https://router.huggingface.co/v1",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "env": "HF_TOKEN",
    },
    "gemini": {
        "base_url": None,
        "model": "gemini-2.0-flash",
        "env": "GEMINI_API_KEY",
    },
}


_resolved_models: Dict[str, str] = {}


def _pick_available_model(base_url: str, key: str) -> Optional[str]:
    try:
        r = requests.get(
            f"{base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=15,
        )
        if not r.ok:
            return None
        items = r.json().get("data", [])
        ids = [m.get("id", "") for m in items if m.get("id")]
        skip = ("whisper", "guard", "tts", "embed", "moderation", "safeguard", "playai")
        chat_ids = [m for m in ids if not any(s in m.lower() for s in skip)]
        for pref in ("llama-3.3", "llama-3.1-8b", "llama-3.1-70b", "llama", "mixtral", "gemma", "qwen"):
            for m in chat_ids:
                if pref in m.lower():
                    return m
        return chat_ids[0] if chat_ids else None
    except Exception:
        return None


def invoke_llm(
    prompt: str,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_tokens: int = 450,
) -> str:
    prov = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    defaults = PROVIDER_DEFAULTS.get(prov, PROVIDER_DEFAULTS["groq"])
    chosen_model = (
        model
        or _resolved_models.get(prov)
        or os.getenv("LLM_MODEL")
        or defaults["model"]
    ).strip()
    chosen_base = (base_url or os.getenv("LLM_BASE_URL") or defaults["base_url"] or "").strip()

    key = (
        api_key
        or os.getenv("LLM_API_KEY", "")
        or os.getenv(defaults["env"], "")
        or os.getenv("GEMINI_API_KEY", "")
    ).strip()

    if not key:
        raise HTTPException(
            status_code=400,
            detail=f"Missing API key for provider '{prov}'. Paste your API key in the form or set LLM_API_KEY on Render.",
        )

    try:
        if prov == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent"
            resp = requests.post(
                url,
                params={"key": key},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=60,
            )
            if not resp.ok:
                raise HTTPException(status_code=502, detail=f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()

        def _post(m: str):
            return requests.post(
                f"{chosen_base.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": m,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": max_tokens,
                },
                timeout=60,
            )

        resp = _post(chosen_model)
        if resp.status_code == 404 or (resp.status_code == 429 and "OTPM" in resp.text):
            fallback = _pick_available_model(chosen_base, key)
            if fallback and fallback != chosen_model:
                _resolved_models[prov] = fallback
                resp = _post(fallback)
        if resp.status_code == 429:
            m = re.search(r"try again in\s+([0-9.]+)s", resp.text)
            wait_s = min(float(m.group(1)) + 0.5, 15.0) if m else 5.0
            time.sleep(wait_s)
            resp = _post(_resolved_models.get(prov, chosen_model))

        if not resp.ok:
            raise HTTPException(status_code=502, detail=f"{prov} API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"{prov} request failed: {type(exc).__name__}: {exc}")


def fix_arxiv_id(arxiv_id: str) -> str:
    arxiv_id = str(arxiv_id).strip()
    if "." in arxiv_id:
        parts = arxiv_id.split(".")
        if len(parts[0]) == 3:
            parts[0] = "0" + parts[0]
        if len(parts) > 1 and len(parts[1]) < 4:
            parts[1] = parts[1].ljust(4, "0")
        return ".".join(parts)
    return arxiv_id


def extract_text_from_arxiv(arxiv_id: str) -> str:
    clean_id = fix_arxiv_id(arxiv_id)
    pdf_url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    try:
        resp = requests.get(pdf_url, timeout=15)
        if resp.status_code != 200:
            return ""
        doc = fitz.open(stream=resp.content, filetype="pdf")
        text = "".join(page.get_text() for page in doc)
        return re.sub(r"\s+", " ", text).strip()[:15000]
    except Exception:
        return ""


def search_arxiv_live(keywords: List[str], max_results: int = 8) -> List[Dict[str, str]]:
    query = " OR ".join(f'all:"{kw.strip()}"' for kw in keywords[:6] if kw.strip())
    if not query:
        return []
    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results: List[Dict[str, str]] = []
    for entry in root.findall("atom:entry", ns):
        raw_id = entry.findtext("atom:id", default="", namespaces=ns)
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1].split("v")[0]
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="", namespaces=ns)).strip()
        abstract = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=ns)).strip()
        published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
        if arxiv_id and title:
            results.append(
                {
                    "id": arxiv_id,
                    "title": title,
                    "abstract": abstract,
                    "published": published,
                    "url": f"https://arxiv.org/abs/{arxiv_id}",
                }
            )
    return results


class StartRequest(BaseModel):
    query: str = Field(..., min_length=3)
    api_key: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None


class StartResponse(BaseModel):
    template: str
    questions: List[str]
    keywords: List[str]
    mode: str


class RunRequest(BaseModel):
    query: str = Field(..., min_length=3)
    template: str = Field(..., min_length=3)
    keywords: List[str] = Field(..., min_length=1)
    api_key: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    max_papers: int = Field(default=3, ge=2, le=8)


class PaperResult(BaseModel):
    id: str
    title: str
    url: str
    summary: str


class RunResponse(BaseModel):
    papers: List[PaperResult]
    data_summary: str
    review: str
    evaluation: str
    mode: str


@app.get("/api/health")
def health():
    bundle = get_faiss_bundle()
    has_key = bool(
        os.getenv("LLM_API_KEY", "").strip()
        or os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
        or os.getenv("HF_TOKEN", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    return {
        "status": "ok",
        "mode": "faiss" if bundle is not None else "arxiv_live",
        "default_provider": os.getenv("LLM_PROVIDER", "groq"),
        "has_server_key": has_key,
        "faiss_index_present": FAISS_INDEX_PATH.exists(),
        "paper_ids_present": PAPER_IDS_PATH.exists(),
    }


@app.post("/api/start", response_model=StartResponse)
def start_review(req: StartRequest):
    prompt = f"""For the research query below, output:
QUESTIONS:
1. ... (7 concise research questions, one per line)
KEYWORDS:
kw1, kw2, kw3, kw4, kw5, kw6

Query: {req.query}"""

    raw = invoke_llm(prompt, req.api_key, req.provider, req.model, req.base_url, max_tokens=320)
    q_part, _, kw_part = raw.partition("KEYWORDS:")
    q_part = q_part.replace("QUESTIONS:", "").strip()
    questions = [line.strip() for line in q_part.splitlines() if line.strip()]
    template = "\n".join(questions) if questions else raw
    keywords = [kw.strip().rstrip(".") for kw in kw_part.replace("\n", ",").split(",") if kw.strip()]
    if not keywords:
        keywords = [w.strip() for w in req.query.split() if len(w.strip()) > 3][:6]

    mode = "faiss" if get_faiss_bundle() is not None else "arxiv_live"
    return StartResponse(template=template, questions=questions, keywords=keywords, mode=mode)


@app.post("/api/run", response_model=RunResponse)
def run_review(req: RunRequest):
    bundle = get_faiss_bundle()
    mode = "faiss" if bundle is not None else "arxiv_live"

    paper_candidates: List[Dict[str, str]] = []
    if bundle is not None:
        model, index, paper_ids = bundle
        query_text = " ".join(req.keywords)
        query_embedding = model.encode([query_text], convert_to_numpy=True)
        _, I = index.search(query_embedding, k=req.max_papers)
        for idx in I[0]:
            pid = str(paper_ids[idx])
            paper_candidates.append(
                {
                    "id": pid,
                    "title": f"arXiv:{pid}",
                    "abstract": "",
                    "url": f"https://arxiv.org/abs/{fix_arxiv_id(pid)}",
                }
            )
    else:
        paper_candidates = search_arxiv_live(req.keywords, max_results=req.max_papers)

    if not paper_candidates:
        raise HTTPException(status_code=404, detail="No papers found for the provided keywords.")

    docs_for_prompt: List[Dict[str, str]] = []
    for paper in paper_candidates[: req.max_papers]:
        full_text = extract_text_from_arxiv(paper["id"])
        source_text = full_text or paper.get("abstract", "")
        if not source_text:
            continue
        docs_for_prompt.append({**paper, "excerpt": source_text[:1800]})

    if not docs_for_prompt:
        raise HTTPException(status_code=502, detail="Could not extract or summarize any retrieved papers.")

    papers_block = "\n\n".join(
        f"[{i + 1}] {p['title']} (arXiv:{p['id']})\nExcerpt: {p['excerpt']}"
        for i, p in enumerate(docs_for_prompt)
    )

    synth_prompt = f"""Query: {req.query}
Questions:
{req.template}

Papers:
{papers_block}

Respond in valid JSON with keys:
- "summaries": list of {len(docs_for_prompt)} short strings (2 sentences each, in order)
- "data_summary": one concise paragraph synthesizing answers to the questions
- "review": a structured Related Work section with headings (Introduction, Methods, Key Findings, Open Challenges)
- "evaluation": either "ACCEPTABLE" or "NEEDS IMPROVEMENT"
Return JSON only."""

    raw = invoke_llm(synth_prompt, req.api_key, req.provider, req.model, req.base_url, max_tokens=620)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
    except Exception:
        parsed = {
            "summaries": [p["abstract"][:300] or p["excerpt"][:300] for p in docs_for_prompt],
            "data_summary": cleaned,
            "review": cleaned,
            "evaluation": "ACCEPTABLE",
        }

    sum_list = parsed.get("summaries") or []
    summarized_papers = [
        PaperResult(
            id=p["id"],
            title=p["title"],
            url=p["url"],
            summary=str(sum_list[i]) if i < len(sum_list) else (p["abstract"][:300] or p["excerpt"][:300]),
        )
        for i, p in enumerate(docs_for_prompt)
    ]

    return RunResponse(
        papers=summarized_papers,
        data_summary=str(parsed.get("data_summary", "")),
        review=str(parsed.get("review", "")),
        evaluation=str(parsed.get("evaluation", "ACCEPTABLE")),
        mode=mode,
    )


# Serve static website assets and index.html from the same origin
if (BASE_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(BASE_DIR / "assets")), name="assets")


@app.get("/")
def serve_index():
    return FileResponse(str(BASE_DIR / "index.html"))


@app.get("/favicon.svg")
def serve_favicon():
    return FileResponse(str(BASE_DIR / "favicon.svg"))


@app.get("/README.md")
def serve_readme():
    return FileResponse(str(BASE_DIR / "README.md"))
