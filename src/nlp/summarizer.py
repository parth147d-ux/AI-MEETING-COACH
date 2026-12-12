"""Meeting summarization, key topic extraction, and decision detection."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.helpers import format_timestamp

DECISION_CUES = re.compile(
    r"\b(decided|agreed|approved|confirmed|resolved|finalized|concluded|"
    r"let's go with|we will use|the plan is|settled on)\b",
    flags=re.IGNORECASE,
)


def split_sentences(text: str) -> List[str]:
    """Split transcript text into clean sentences."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    raw = re.split(r"(?<=[.!?])\s+", cleaned)
    return [s.strip() for s in raw if len(s.strip()) > 3]


def summarize_meeting(
    transcript_text: str,
    segments: Optional[List[Dict[str, Any]]] = None,
    max_sentences: int = 5,
    top_k_topics: int = 6,
) -> Dict[str, Any]:
    """Generate an extractive summary, key points, decisions, and top topics."""
    sentences = split_sentences(transcript_text)
    if not sentences and segments:
        sentences = [
            str(seg.get("text", "")).strip()
            for seg in segments
            if str(seg.get("text", "")).strip()
        ]

    if not sentences:
        return {
            "summary": "No speech content was available to summarize.",
            "key_points": [],
            "decisions": [],
            "topics": [],
            "method": "tfidf-textrank",
        }

    if len(sentences) <= max_sentences:
        key_points = sentences
    else:
        key_points = _rank_sentences_tfidf(sentences, max_sentences)

    summary = " ".join(key_points)
    decisions = [s for s in sentences if DECISION_CUES.search(s)][:6]
    topics = _extract_topics(transcript_text, top_k=top_k_topics)
    topic_chapters = segment_topic_chapters(segments) if segments else []

    return {
        "summary": summary,
        "key_points": key_points,
        "decisions": decisions,
        "topics": topics,
        "chapters": topic_chapters,
        "method": "tfidf-textrank",
    }


def segment_topic_chapters(
    segments: List[Dict[str, Any]],
    similarity_threshold: float = 0.12,
    min_segments_per_chapter: int = 2,
) -> List[Dict[str, Any]]:
    """Detect topic shifts across timestamped segments using TF-IDF similarity."""
    clean_segs = [s for s in segments if len(str(s.get("text", "")).strip()) > 10]
    if len(clean_segs) < 3:
        return []

    texts = [str(s["text"]).strip() for s in clean_segs]
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=400)
        tfidf = vec.fit_transform(texts)
    except ValueError:
        return []

    chapters: List[Dict[str, Any]] = []
    cur_start_idx = 0

    for i in range(1, len(clean_segs)):
        if i - cur_start_idx < min_segments_per_chapter:
            continue
        prev_block = np.asarray(tfidf[cur_start_idx:i].mean(axis=0))
        cur_vec = tfidf[i].toarray()
        sim = float(cosine_similarity(prev_block, cur_vec)[0][0])
        if sim < similarity_threshold:
            chapters.append(_build_chapter(clean_segs[cur_start_idx:i]))
            cur_start_idx = i

    chapters.append(_build_chapter(clean_segs[cur_start_idx:]))
    return chapters


def _build_chapter(group: List[Dict[str, Any]]) -> Dict[str, Any]:
    start = float(group[0].get("start", 0.0))
    end = float(group[-1].get("end", start))
    combined = " ".join(str(s.get("text", "")).strip() for s in group)
    keywords = _extract_topics(combined, top_k=3)
    title = " / ".join(k.title() for k in keywords) if keywords else "Discussion Segment"
    return {
        "start": round(start, 2),
        "end": round(end, 2),
        "timestamp": format_timestamp(start),
        "title": title,
        "preview": combined[:180] + ("..." if len(combined) > 180 else ""),
    }


def _rank_sentences_tfidf(sentences: List[str], top_n: int) -> List[str]:
    """Rank sentences by TF-IDF graph centrality (TextRank-style) preserving order."""
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=1000)
        tfidf = vec.fit_transform(sentences)
        sim_matrix = cosine_similarity(tfidf)
        np.fill_diagonal(sim_matrix, 0.0)
        scores = sim_matrix.sum(axis=1)

        # Slight boost for opening/closing context sentences
        if len(scores) >= 2:
            scores[0] *= 1.15
            scores[-1] *= 1.08

        top_indices = sorted(np.argsort(scores)[-top_n:].tolist())
        return [sentences[i] for i in top_indices]
    except ValueError:
        # Fallback if vocabulary is empty (e.g. only stopwords)
        return sentences[:top_n]


def _extract_topics(text: str, top_k: int = 6) -> List[str]:
    """Extract top unigram/bigram topics using TF-IDF weighting."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned.split()) < 4:
        return []
    try:
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
        )
        matrix = vec.fit_transform([cleaned])
        names = vec.get_feature_names_out()
        weights = matrix.toarray()[0]
        ranked = sorted(zip(names, weights), key=lambda x: x[1], reverse=True)
        topics: List[str] = []
        for term, _ in ranked:
            if len(term) > 2 and not any(term in existing for existing in topics):
                topics.append(term)
            if len(topics) >= top_k:
                break
        return topics
    except ValueError:
        return []
