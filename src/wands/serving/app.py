"""FastAPI search service for the WANDS search pipeline."""

import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from wands.utils.paths import MODEL_DIR, PROCESSED_DIR
from wands.utils.paths import ROOT as APP_ROOT

load_dotenv()

log = logging.getLogger("wands")
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")

LTR_MODEL_DIR = MODEL_DIR / "ltr"

state: dict = {}


def load_models():
    """Load all pipeline components into memory."""
    import lightgbm as lgb
    import pandas as pd

    state["loading"] = True
    log.info("Loading product data...")
    products_df = pd.read_parquet(PROCESSED_DIR / "products.parquet")
    state["products"] = products_df
    state["products_indexed"] = products_df.set_index("product_id")

    log.info("Loading LambdaMART model...")
    state["ltr_model"] = lgb.Booster(model_file=str(LTR_MODEL_DIR / "lambdamart.txt"))

    log.info("Loading BM25 retriever...")
    from wands.retrieval.bm25 import BM25Retriever

    state["bm25"] = BM25Retriever()

    log.info("Loading Dense retriever...")
    from wands.retrieval.dense import DenseRetriever

    finetuned = MODEL_DIR / "dense_finetuned"
    model_name = str(finetuned) if finetuned.exists() else "all-MiniLM-L6-v2"
    state["dense"] = DenseRetriever(model_name=model_name)

    log.info("Setting up hybrid retriever...")
    from wands.retrieval.hybrid import HybridRetriever

    state["hybrid"] = HybridRetriever(bm25=state["bm25"], dense=state["dense"])

    log.info("Setting up feature builder...")
    from wands.rerank.features import FEATURE_NAMES, FeatureBuilder

    state["feature_builder"] = FeatureBuilder(state["bm25"], state["dense"])
    state["feature_names"] = FEATURE_NAMES

    if os.environ.get("ANTHROPIC_API_KEY"):
        log.info("Loading LLM query parser...")
        from wands.llm.explainer import Explainer
        from wands.llm.query_parser import QueryParser

        state["parser"] = QueryParser()
        state["explainer"] = Explainer()
    else:
        log.info("No ANTHROPIC_API_KEY set, LLM features disabled")

    state["loading"] = False
    state["ready"] = True
    log.info("All models loaded.")


def _load_models_safe():
    try:
        load_models()
    except Exception as e:
        log.error(f"ERROR loading models: {e}", exc_info=True)
        state["error"] = str(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    thread = threading.Thread(target=_load_models_safe, daemon=True)
    thread.start()
    yield
    state.clear()


app = FastAPI(
    title="WANDS Search Engine",
    description="Search relevance system on Wayfair's WANDS dataset",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchResult(BaseModel):
    product_id: int
    product_name: str
    product_class: str
    category: str
    score: float
    explanation: str | None = None


class SearchResponse(BaseModel):
    query: str
    num_results: int
    latency_ms: float
    parsed_constraints: dict | None = None
    results: list[SearchResult]


@app.get("/health")
def health():
    if state.get("error"):
        return {"status": "error", "error": state["error"], "models_loaded": False}
    return {
        "status": "ready" if state.get("ready") else "loading",
        "models_loaded": state.get("ready", False),
        "llm_enabled": "parser" in state,
    }


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="Search query"),
    k: int = Query(10, ge=1, le=100, description="Number of results"),
    explain: bool = Query(False, description="Include LLM explanations"),
):
    import numpy as np

    if not state.get("ready"):
        raise HTTPException(status_code=503, detail="Models still loading, try again shortly")

    start = time.time()

    hybrid = state["hybrid"]
    feature_builder = state["feature_builder"]
    ltr_model = state["ltr_model"]
    products = state["products_indexed"]
    feature_names = state["feature_names"]

    # Step 1: Retrieve candidates
    candidates = hybrid.search(q, k=100)

    # Step 2: Build features and rerank with LTR
    features = feature_builder.build_features(q, candidates)
    X = np.array([[f[name] for name in feature_names] for f in features], dtype="float32")
    scores = ltr_model.predict(X)

    # Step 3: LLM constraint boosting (if available)
    parsed = None
    if "parser" in state:
        from wands.llm.router import is_hard_query

        if is_hard_query(q):
            parsed = state["parser"].parse(q)
            boosts = _compute_boosts(candidates, parsed, products)
            norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
            scores = norm_scores + 0.3 * boosts

    # Sort and take top-k
    ranked_indices = np.argsort(-scores)[:k]

    # Build results
    results = []
    for idx in ranked_indices:
        pid = candidates[idx]
        try:
            p = products.loc[pid]
            name = str(p.get("product_name", ""))
            pclass = str(p.get("product_class", ""))
            cat = str(p.get("category hierarchy", ""))
        except KeyError:
            name, pclass, cat = "", "", ""

        explanation = None
        if explain and "explainer" in state:
            try:
                explanation = state["explainer"].explain(q, p.to_dict())
            except Exception:
                pass

        results.append(
            SearchResult(
                product_id=int(pid),
                product_name=name,
                product_class=pclass,
                category=cat,
                score=round(float(scores[idx]), 4),
                explanation=explanation,
            )
        )

    elapsed = (time.time() - start) * 1000

    return SearchResponse(
        query=q,
        num_results=len(results),
        latency_ms=round(elapsed, 1),
        parsed_constraints=parsed,
        results=results,
    )


def _compute_boosts(candidates, constraints, products):
    """Score boosts from LLM-parsed constraints."""
    import re

    import numpy as np

    boosts = np.zeros(len(candidates))
    for i, pid in enumerate(candidates):
        try:
            p = products.loc[pid]
        except KeyError:
            continue

        score = 0.0
        name = str(p.get("product_name", "")).lower()
        desc = str(p.get("product_description", "")).lower()
        features = str(p.get("product_features", "")).lower()
        category = str(p.get("product_class", "")).lower()
        hierarchy = str(p.get("category hierarchy", "")).lower()
        all_text = f"{name} {desc} {features} {category} {hierarchy}"

        if constraints.get("product_type"):
            pt = constraints["product_type"].lower()
            if pt in name or pt in category:
                score += 1.0
            elif pt in all_text:
                score += 0.5
        if constraints.get("style") and constraints["style"].lower() in all_text:
            score += 0.8
        if constraints.get("color"):
            color = constraints["color"].lower()
            if color in name or color in features:
                score += 0.7
        if constraints.get("material"):
            mat = constraints["material"].lower()
            if mat in name or mat in features or mat in desc:
                score += 0.7
        if constraints.get("room"):
            room = constraints["room"].lower()
            if room in hierarchy or room in desc:
                score += 0.5
        if constraints.get("brand") and constraints["brand"].lower() in name:
            score += 1.0
        if constraints.get("size"):
            size = constraints["size"].lower()
            if size in name or size in features:
                score += 0.6

        price_match = re.search(r"price[:\s]*\$?([\d,]+\.?\d*)", features, re.IGNORECASE)
        if price_match:
            try:
                price = float(price_match.group(1).replace(",", ""))
                if constraints.get("price_max") and price > constraints["price_max"]:
                    score -= 1.5
                if constraints.get("price_min") and price < constraints["price_min"]:
                    score -= 0.5
            except ValueError:
                pass

        boosts[i] = score
    return boosts


@app.get("/", response_class=HTMLResponse)
def ui():
    """Serve the search UI."""
    candidates = [
        Path(__file__).resolve().parent / "ui.html",
        APP_ROOT / "src" / "wands" / "serving" / "ui.html",
    ]
    for path in candidates:
        if path.exists():
            return path.read_text()
    return "<h1>WANDS Search Engine</h1><p>UI not found. Use /search?q=your+query</p>"
