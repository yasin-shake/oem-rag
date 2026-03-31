import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import chromadb
import requests
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import APIConnectionError, APIError, RateLimitError
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf

_MAX_HISTORY_TURNS = 10  # user+assistant pairs to keep in conversation history
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must",
        "shall", "can", "need", "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
        "into", "through", "during", "before", "after", "above", "below", "between", "under",
        "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
        "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "just", "and", "but", "if", "or", "because", "until",
        "while", "this", "that", "these", "those", "what", "which", "who", "whom", "i", "you", "he",
        "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "its", "our",
        "their",
    }
)


@dataclass
class Settings:
    openai_api_key: str
    openai_base_url: Optional[str]
    chat_model: str
    embed_model: str
    knowledge_dir: Path
    chroma_dir: Path
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    embed_batch_size: int
    upsert_batch_size: int
    parse_strategy: str
    top_k: int


def load_settings() -> Settings:
    if not Path(".env").exists():
        print("Warning: no .env file found, using defaults. Copy .env.example to .env to configure.")
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required. Add it to .env before running.")
    return Settings(
        openai_api_key=api_key,
        openai_base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
        knowledge_dir=Path(os.getenv("RAG_KNOWLEDGE_DIR", "knowledge")),
        chroma_dir=Path(os.getenv("RAG_CHROMA_DIR", ".chroma_db")),
        collection_name=os.getenv("RAG_COLLECTION_NAME", "pdf_knowledge"),
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1200")),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "120")),
        embed_batch_size=int(os.getenv("RAG_EMBED_BATCH_SIZE", "64")),
        upsert_batch_size=int(os.getenv("RAG_UPSERT_BATCH_SIZE", "24")),
        parse_strategy=os.getenv("RAG_PARSE_STRATEGY", "fast"),
        top_k=int(os.getenv("RAG_TOP_K", "8")),
    )


def _openai_headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def check_openai_connectivity(settings: Settings) -> None:
    base_url = (settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
    try:
        response = requests.get(
            f"{base_url}/models",
            headers=_openai_headers(settings.openai_api_key),
            timeout=10,
        )
        if response.status_code >= 400:
            detail = response.text[:300]
            raise RuntimeError(f"OpenAI connectivity check failed ({response.status_code}): {detail}")
    except requests.RequestException as exc:
        raise RuntimeError(f"OpenAI connectivity check failed: {exc}") from exc


def get_vectorstore(settings: Settings, embedder: OpenAIEmbeddings) -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_dir),
        embedding_function=embedder,
    )


def get_embedder(settings: Settings) -> OpenAIEmbeddings:
    kwargs = {
        "api_key": settings.openai_api_key,
        "model": settings.embed_model,
        "chunk_size": settings.embed_batch_size,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return OpenAIEmbeddings(**kwargs)


def get_chat_model(settings: Settings) -> ChatOpenAI:
    kwargs = {"api_key": settings.openai_api_key, "model": settings.chat_model, "temperature": 0.35}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**kwargs)


def iter_pdf_paths(knowledge_dir: Path) -> Iterable[Path]:
    if not knowledge_dir.exists():
        raise FileNotFoundError(f"Knowledge directory does not exist: {knowledge_dir}")
    return sorted(knowledge_dir.glob("*.pdf"))


def _question_keywords(question: str) -> set[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", question.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _keyword_overlap_score(doc: str, keywords: set[str]) -> int:
    if not keywords:
        return 0
    lower = doc.lower()
    return sum(1 for w in keywords if w in lower)


def rerank_chunks(
    documents: List[str],
    metadatas: List[dict],
    distances: Optional[List[float]],
    question: str,
    top_k: int,
) -> Tuple[List[str], List[dict]]:
    keywords = _question_keywords(question)
    dists = distances if distances is not None else [0.0] * len(documents)
    scored = list(zip(documents, metadatas, dists))
    scored.sort(key=lambda x: (-_keyword_overlap_score(x[0], keywords), x[2]))
    top = scored[:top_k]
    return [t[0] for t in top], [t[1] for t in top]


def build_doc_id(source: str, page: int, chunk_idx: int, chunk: str) -> str:
    digest = hashlib.md5(chunk.encode("utf-8")).hexdigest()[:12]
    return f"{source}:p{page}:c{chunk_idx}:{digest}"


def _add_documents_with_retry(
    vectorstore: Chroma,
    docs: List[Document],
    ids: List[str],
    batch_size: int,
    retries: int = 3,
) -> None:
    if batch_size <= 0:
        raise ValueError("RAG_UPSERT_BATCH_SIZE must be greater than 0.")

    total = len(docs)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        docs_batch = docs[start:end]
        ids_batch = ids[start:end]
        attempt = 0
        while True:
            try:
                vectorstore.add_documents(documents=docs_batch, ids=ids_batch)
                break
            except (APIConnectionError, RateLimitError, APIError) as exc:
                attempt += 1
                if attempt >= retries:
                    raise RuntimeError(
                        f"Vectorstore add_documents failed for chunks {start}-{end - 1}: {exc}"
                    ) from exc
                wait_seconds = 2 ** attempt
                print(
                    f"  Add documents retry {attempt}/{retries - 1} for chunks {start}-{end - 1} "
                    f"after error: {exc}. Waiting {wait_seconds}s..."
                )
                time.sleep(wait_seconds)


def _safe_page_number(metadata: object) -> int:
    page = getattr(metadata, "page_number", None)
    if isinstance(page, int) and page > 0:
        return page
    return -1


def _is_garbled(text: str) -> bool:
    """Return True if text contains CID-encoded characters that could not be decoded."""
    if not text or len(text.strip()) < 10:
        return True
    return text.count("(cid:") > 5


def _ocr_page_text(pdf_path: Path, page_number: int, dpi: int = 300) -> str:
    """Render a PDF page as an image and extract text via OCR. page_number is 1-indexed."""
    from pdf2image import convert_from_path as _convert
    import pytesseract as _tess
    images = _convert(str(pdf_path), dpi=dpi, first_page=page_number, last_page=page_number)
    return _tess.image_to_string(images[0])


def _chunk_ocr_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Paragraph-aware chunker for OCR output."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: List[str] = []
    buf = ""
    for p in paras:
        candidate = f"{buf}\n\n{p}" if buf else p
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            if buf:
                out.append(buf)
            buf = p[:chunk_size] if len(p) > chunk_size else p
    if buf:
        out.append(buf)
    return [c for c in out if c.strip()]


def parse_pdf_to_documents(
    pdf_path: Path,
    chunk_size: int,
    chunk_overlap: int,
    parse_strategy: str,
) -> List[Document]:
    elements = partition_pdf(filename=str(pdf_path), strategy=parse_strategy)

    # Group elements by page and detect pages with undecodable font encodings.
    page_elements: dict[int, list] = {}
    for e in elements:
        page = getattr(getattr(e, "metadata", None), "page_number", None)
        if page:
            page_elements.setdefault(page, []).append(e)

    garbled_pages: set[int] = {
        page for page, elems in page_elements.items()
        if _is_garbled(" ".join(str(getattr(e, "text", "") or "") for e in elems))
    }

    docs: List[Document] = []

    # Chunk clean elements using unstructured's structure-aware splitter.
    clean_elements = [
        e for e in elements
        if getattr(getattr(e, "metadata", None), "page_number", None) not in garbled_pages
    ]
    if clean_elements:
        chunks = chunk_by_title(
            elements=clean_elements,
            max_characters=chunk_size,
            new_after_n_chars=chunk_size,
            overlap=chunk_overlap,
            overlap_all=True,
        )
        for chunk_idx, chunk in enumerate(chunks):
            content = str(getattr(chunk, "text", "") or "").strip()
            if not content:
                continue
            page = _safe_page_number(getattr(chunk, "metadata", None))
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": pdf_path.name,
                        "page": page if page > 0 else "?",
                        "chunk": chunk_idx,
                        "type": "text",
                    },
                )
            )

    # OCR fallback for pages where font encoding could not be decoded.
    if garbled_pages:
        print(f"  OCR fallback for {len(garbled_pages)} page(s) with unreadable fonts...", flush=True)
        for page_num in sorted(garbled_pages):
            print(f"    OCR page {page_num}/{max(garbled_pages)}...", end="\r", flush=True)
            try:
                ocr_text = _ocr_page_text(pdf_path, page_num)
                text_chunks = _chunk_ocr_text(ocr_text, chunk_size, chunk_overlap)
                for c_idx, c_text in enumerate(text_chunks):
                    docs.append(
                        Document(
                            page_content=c_text,
                            metadata={
                                "source": pdf_path.name,
                                "page": page_num,
                                "chunk": c_idx,
                                "type": "text",
                            },
                        )
                    )
            except Exception as exc:
                print(f"  OCR failed for page {page_num}: {exc}", flush=True)
        print(f"  OCR complete for {len(garbled_pages)} page(s).      ", flush=True)

    return docs


def ingest(settings: Settings, rebuild: bool = False) -> None:
    chroma_client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    if rebuild:
        try:
            chroma_client.delete_collection(name=settings.collection_name)
            print("Rebuilt vector index (old records removed).")
        except Exception:
            pass
    embedder = get_embedder(settings)
    vectorstore = get_vectorstore(settings, embedder)

    pdf_paths = list(iter_pdf_paths(settings.knowledge_dir))
    if not pdf_paths:
        print(f"No PDFs found in {settings.knowledge_dir}")
        return

    upserted = 0
    for pdf_path in pdf_paths:
        print(f"Ingesting {pdf_path.name}...")
        docs = parse_pdf_to_documents(
            pdf_path,
            settings.chunk_size,
            settings.chunk_overlap,
            settings.parse_strategy,
        )
        if not docs:
            print(f"  No extractable content found in {pdf_path.name}.")
            continue

        ids: List[str] = []
        for d in docs:
            page = d.metadata.get("page", "?")
            page_num = int(page) if isinstance(page, int) else -1
            chunk_idx = int(d.metadata.get("chunk", 0))
            ids.append(build_doc_id(pdf_path.name, page_num, chunk_idx, d.page_content))
        _add_documents_with_retry(
            vectorstore=vectorstore,
            docs=docs,
            ids=ids,
            batch_size=settings.upsert_batch_size,
        )
        upserted += len(ids)
        print(f"  Upserted {len(ids)} chunks.")

    print(f"Ingestion complete. Upserted {upserted} chunks into '{settings.collection_name}'.")


def query_context(
    vectorstore: Chroma,
    question: str,
    top_k: int,
) -> Tuple[str, List[dict]]:
    count = vectorstore._collection.count()
    if count == 0:
        return "", []

    fetch_n = min(max(top_k * 4, top_k + 12), count)
    results = vectorstore.similarity_search_with_score(question, k=fetch_n)
    documents = [doc.page_content for doc, _score in results]
    metadatas = [doc.metadata for doc, _score in results]
    distances = [float(score) for _doc, score in results]
    if not documents:
        return "", []
    if len(distances) != len(documents):
        distances = None

    documents, metadatas = rerank_chunks(documents, metadatas, distances, question, top_k)

    context_parts = []
    for idx, (doc, metadata) in enumerate(zip(documents, metadatas), start=1):
        source = metadata.get("source", "unknown")
        page = metadata.get("page", "?")
        label = f"[{idx}] {source} page {page}"
        context_parts.append(f"{label}\n{doc}")
    return "\n\n".join(context_parts), metadatas


def _is_short_greeting_or_thanks(text: str) -> bool:
    t = text.lower().strip()
    if len(t) > 50:
        return False
    return bool(re.match(r"^(hi|hello|hey|thanks|thank you|bye|goodbye|ok|okay)\b[\s!.?]*$", t))


def _history_to_text(history: List[Tuple[str, str]]) -> str:
    if not history:
        return "None"
    out: List[str] = []
    for user_q, assistant_a in history[-_MAX_HISTORY_TURNS:]:
        out.append(f"User: {user_q}\nAssistant: {assistant_a}")
    return "\n\n".join(out)


def chat(settings: Settings) -> None:
    embedder = get_embedder(settings)
    vectorstore = get_vectorstore(settings, embedder)
    llm = get_chat_model(settings)

    if vectorstore._collection.count() == 0:
        print("Vector index is empty. Run ingest first:")
        print("  python rag_app.py ingest")
        return

    conversation: List[Tuple[str, str]] = []
    print("RAG chat ready. Type 'exit' or 'quit' to stop.")

    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if _is_short_greeting_or_thanks(question):
            print(
                "\nAssistant: I answer questions from the indexed workshop PDFs in "
                f"`{settings.knowledge_dir}`. Ask something specific from the manual."
            )
            continue

        t_total_start = time.perf_counter()
        t_retrieval_start = time.perf_counter()
        context, metadatas = query_context(vectorstore, question, settings.top_k)
        t_retrieval = time.perf_counter() - t_retrieval_start
        if not context:
            print("\nAssistant: I could not find relevant context in the indexed PDFs.")
            continue

        prompt_payload = {
            "instruction": (
                "You are a technical assistant for a workshop/service manual. "
                "Use only the supplied context. If context is incomplete, say what is known and unknown. "
                "If context is not relevant, say you do not know."
            ),
            "history": _history_to_text(conversation),
            "context": context,
            "question": question,
        }
        prompt = (
            "Follow the instruction and answer clearly.\n\n"
            f"{json.dumps(prompt_payload, ensure_ascii=True, indent=2)}"
        )

        t_gen_start = time.perf_counter()
        response = llm.invoke([HumanMessage(content=prompt)])
        t_generation = time.perf_counter() - t_gen_start
        t_total = time.perf_counter() - t_total_start

        answer = str(response.content)
        conversation.append((question, answer))
        if len(conversation) > _MAX_HISTORY_TURNS:
            conversation = conversation[-_MAX_HISTORY_TURNS:]

        print(f"\nAssistant: {answer}")
        print(
            f"\nTiming: retrieval {t_retrieval:.2f}s | generation {t_generation:.2f}s | total {t_total:.2f}s"
        )
        print("\nSources:")
        seen = set()
        for metadata in metadatas:
            key = (metadata.get("source"), metadata.get("page"), metadata.get("chunk"))
            if key in seen:
                continue
            seen.add(key)
            print(
                f"- {metadata.get('source', 'unknown')} page {metadata.get('page', '?')} "
                f"(chunk {metadata.get('chunk', '?')})"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local PDF RAG with Unstructured + OpenAI (LangChain) + Chroma."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDFs into vector store.")
    ingest_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete existing vectors before ingesting.",
    )
    subparsers.add_parser("chat", help="Start interactive CLI chat.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        settings = load_settings()
        check_openai_connectivity(settings)
        if args.command == "ingest":
            ingest(settings, rebuild=args.rebuild)
        elif args.command == "chat":
            chat(settings)
        else:
            raise ValueError(f"Unsupported command: {args.command}")
    except KeyboardInterrupt:
        print("\nStopped.")
        return 1
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
