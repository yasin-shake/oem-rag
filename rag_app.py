import argparse
import hashlib
import io
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Light stopword filter for keyword reranking (overlap with question).
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "must",
        "shall",
        "can",
        "need",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "just",
        "and",
        "but",
        "if",
        "or",
        "because",
        "until",
        "while",
        "this",
        "that",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "i",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "me",
        "him",
        "her",
        "us",
        "them",
        "my",
        "your",
        "its",
        "our",
        "their",
    }
)

try:
    from pdf2image import convert_from_path as _convert_from_path

    _PDF2IMAGE_AVAILABLE = True
except ImportError:
    _PDF2IMAGE_AVAILABLE = False

import chromadb
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv
from ollama import Client
from pypdf import PdfReader

_MAX_HISTORY_TURNS = 10  # user+assistant pairs to keep in conversation history


@dataclass
class Settings:
    ollama_base_url: str
    chat_model: str
    embed_model: str
    vision_model: str
    vision_dpi: int
    knowledge_dir: Path
    chroma_dir: Path
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int


def load_settings() -> Settings:
    if not Path(".env").exists():
        print(
            "Warning: no .env file found, using defaults. "
            "Copy .env.example to .env to configure."
        )
    load_dotenv()
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.1"),
        embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        vision_model=os.getenv("OLLAMA_VISION_MODEL", "llava"),
        vision_dpi=int(os.getenv("RAG_VISION_DPI", "96")),
        knowledge_dir=Path(os.getenv("RAG_KNOWLEDGE_DIR", "knowledge")),
        chroma_dir=Path(os.getenv("RAG_CHROMA_DIR", ".chroma_db")),
        collection_name=os.getenv("RAG_COLLECTION_NAME", "pdf_knowledge"),
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "150")),
        top_k=int(os.getenv("RAG_TOP_K", "8")),
    )


def get_client_and_collection(settings: Settings) -> tuple[Client, Collection]:
    ollama_client = Client(host=settings.ollama_base_url)
    chroma_client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    collection = chroma_client.get_or_create_collection(name=settings.collection_name)
    return ollama_client, collection


def iter_pdf_paths(knowledge_dir: Path) -> Iterable[Path]:
    if not knowledge_dir.exists():
        raise FileNotFoundError(f"Knowledge directory does not exist: {knowledge_dir}")
    return sorted(knowledge_dir.glob("*.pdf"))


def _window_chunks(block: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if not block.strip():
        return []
    chunks: list[str] = []
    start = 0
    while start < len(block):
        end = start + chunk_size
        chunks.append(block[start:end])
        if end >= len(block):
            break
        start = end - chunk_overlap
    return chunks


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split on paragraph breaks first so tables/lists stay less scrambled than one long line."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    if not paras:
        single = " ".join(text.split())
        return _window_chunks(single, chunk_size, chunk_overlap) if single else []

    out: list[str] = []
    buf = ""
    for p in paras:
        candidate = f"{buf}\n\n{p}" if buf else p
        if len(candidate) <= chunk_size:
            buf = candidate
            continue
        if buf:
            out.extend(_window_chunks(buf, chunk_size, chunk_overlap))
            buf = ""
        if len(p) <= chunk_size:
            buf = p
        else:
            out.extend(_window_chunks(p, chunk_size, chunk_overlap))
    if buf:
        out.extend(_window_chunks(buf, chunk_size, chunk_overlap))
    return [c for c in out if c.strip()]


def _question_keywords(question: str) -> set[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", question.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _keyword_overlap_score(doc: str, keywords: set[str]) -> int:
    if not keywords:
        return 0
    lower = doc.lower()
    return sum(1 for w in keywords if w in lower)


def rerank_chunks(
    documents: list[str],
    metadatas: list[dict],
    distances: list[float] | None,
    question: str,
    top_k: int,
) -> tuple[list[str], list[dict]]:
    """Prefer chunks that share terms with the question; break ties with embedding distance."""
    keywords = _question_keywords(question)
    dists = distances if distances is not None else [0.0] * len(documents)
    scored = list(zip(documents, metadatas, dists))
    scored.sort(key=lambda x: (-_keyword_overlap_score(x[0], keywords), x[2]))
    top = scored[:top_k]
    return [t[0] for t in top], [t[1] for t in top]


def build_doc_id(source: str, page: int, chunk_idx: int, chunk: str) -> str:
    digest = hashlib.md5(chunk.encode("utf-8")).hexdigest()[:12]
    return f"{source}:p{page}:c{chunk_idx}:{digest}"


def embed_text(client: Client, model: str, text: str) -> list[float]:
    response = client.embed(model=model, input=text)
    return response.embeddings[0]


def embed_batch(client: Client, model: str, texts: list[str]) -> list[list[float]]:
    response = client.embed(model=model, input=texts)
    return response.embeddings


def render_page_as_bytes(pdf_path: Path, page_number: int, dpi: int, max_dim: int = 1024) -> bytes:
    """Render a single PDF page to JPEG bytes, capped at max_dim on the longest side.

    Requires poppler on PATH.
    """
    if not _PDF2IMAGE_AVAILABLE:
        raise RuntimeError(
            "pdf2image is not installed. Run: pip install pdf2image\n"
            "Also install poppler and add it to PATH:\n"
            "  Windows: https://github.com/oschwartz10612/poppler-windows/releases/\n"
            "  macOS:   brew install poppler\n"
            "  Linux:   apt install poppler-utils"
        )
    pages = _convert_from_path(
        str(pdf_path), dpi=dpi, first_page=page_number, last_page=page_number
    )
    img = pages[0]
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)))
    # Convert to RGB before JPEG (PDF pages may be RGBA)
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def caption_page_image(client: Client, model: str, image_bytes: bytes) -> str:
    """Generate a technical description of a PDF page using a vision LLM."""
    response = client.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are captioning a page from a workshop/service manual for a technical search system. "
                    "Describe all visible content in detail: diagrams, labeled components and their part numbers, "
                    "measurements, torque values, wiring connections, step-by-step procedures shown visually, "
                    "warnings or caution boxes, and any text visible within images or diagrams. "
                    "Be specific — include all numbers, labels, and technical terms you can see."
                ),
                "images": [image_bytes],
            }
        ],
        options={"temperature": 0.1},
    )
    return response.message.content


_VISION_RETRY_DIMS = [768, 512, 384, 256]


def _caption_with_retry(
    client: Client, model: str, pdf_path: Path, page_number: int, dpi: int
) -> str | None:
    """Try captioning a page at progressively smaller sizes until it fits the context window.

    Returns the caption string, or None if all sizes fail.
    """
    for max_dim in _VISION_RETRY_DIMS:
        try:
            image_bytes = render_page_as_bytes(pdf_path, page_number, dpi, max_dim=max_dim)
            return caption_page_image(client, model, image_bytes)
        except Exception as exc:
            msg = str(exc).lower()
            if "context length" in msg or "context window" in msg or "status code: 400" in msg:
                print(
                    f"      Context limit hit at {max_dim}px — retrying smaller...",
                    flush=True,
                )
                continue
            raise  # unexpected error, propagate
    print(
        f"      Page {page_number}: skipped — could not fit in model context window at any size.",
        flush=True,
    )
    return None


def ingest(settings: Settings, rebuild: bool = False, vision: bool = False) -> None:
    if vision and not _PDF2IMAGE_AVAILABLE:
        raise RuntimeError(
            "pdf2image is not installed. Run: pip install pdf2image\n"
            "Also install poppler and add it to PATH:\n"
            "  Windows: https://github.com/oschwartz10612/poppler-windows/releases/\n"
            "  macOS:   brew install poppler\n"
            "  Linux:   apt install poppler-utils"
        )

    ollama_client = Client(host=settings.ollama_base_url)
    chroma_client = chromadb.PersistentClient(path=str(settings.chroma_dir))

    if rebuild:
        try:
            chroma_client.delete_collection(name=settings.collection_name)
            print("Rebuilt vector index (old records removed).")
        except Exception:
            pass  # collection didn't exist yet
    collection = chroma_client.get_or_create_collection(name=settings.collection_name)

    pdf_paths = list(iter_pdf_paths(settings.knowledge_dir))
    if not pdf_paths:
        print(f"No PDFs found in {settings.knowledge_dir}")
        return

    if vision:
        print(f"Vision captioning enabled — model: {settings.vision_model}, DPI: {settings.vision_dpi}")

    upserted = 0
    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        print(f"Ingesting {pdf_path.name} ({total_pages} pages)...", flush=True)

        for page_idx, page in enumerate(reader.pages, start=1):
            if page_idx % 10 == 0 or page_idx == total_pages:
                print(f"  Page {page_idx}/{total_pages}...", flush=True)

            # --- text chunks ---
            page_text = page.extract_text() or ""
            chunks = chunk_text(page_text, settings.chunk_size, settings.chunk_overlap)
            if chunks:
                embeddings = embed_batch(ollama_client, settings.embed_model, chunks)
                ids: list[str] = []
                docs: list[str] = []
                metadatas: list[dict[str, str | int]] = []
                for chunk_idx, chunk in enumerate(chunks):
                    ids.append(build_doc_id(pdf_path.name, page_idx, chunk_idx, chunk))
                    docs.append(chunk)
                    metadatas.append(
                        {"source": pdf_path.name, "page": page_idx, "chunk": chunk_idx, "type": "text"}
                    )
                collection.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)
                upserted += len(ids)

            # --- vision caption ---
            if vision:
                print(f"    Captioning page {page_idx}/{total_pages} with {settings.vision_model}...", flush=True)
                caption = _caption_with_retry(
                    ollama_client, settings.vision_model, pdf_path, page_idx, settings.vision_dpi
                )
                if caption and caption.strip():
                    digest = hashlib.md5(caption.encode("utf-8")).hexdigest()[:12]
                    vision_id = f"{pdf_path.name}:p{page_idx}:vision:{digest}"
                    vision_embedding = embed_text(ollama_client, settings.embed_model, caption)
                    collection.upsert(
                        ids=[vision_id],
                        documents=[caption],
                        embeddings=[vision_embedding],
                        metadatas=[
                            {"source": pdf_path.name, "page": page_idx, "chunk": "vision", "type": "vision"}
                        ],
                    )
                    upserted += 1

    print(f"Ingestion complete. Upserted {upserted} chunks into '{settings.collection_name}'.")


def query_context(
    client: Client, collection: Collection, embed_model: str, question: str, top_k: int
) -> tuple[str, list[dict]]:
    count = collection.count()
    if count == 0:
        return "", []

    # Pull extra candidates; vector search often surfaces dense code tables for "diagnose" queries.
    fetch_n = min(max(top_k * 4, top_k + 12), count)
    question_embedding = embed_text(client, embed_model, question)
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=fetch_n,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    if not documents:
        return "", []
    if len(distances) != len(documents):
        distances = None

    documents, metadatas = rerank_chunks(
        documents, metadatas, distances, question, top_k
    )

    context_parts = []
    for idx, (doc, metadata) in enumerate(zip(documents, metadatas), start=1):
        source = metadata.get("source", "unknown")
        page = metadata.get("page", "?")
        chunk_type = metadata.get("type", "text")
        label = f"[{idx}] {source} page {page}" + (" [diagram]" if chunk_type == "vision" else "")
        context_parts.append(f"{label}\n{doc}")
    return "\n\n".join(context_parts), metadatas


def _is_short_greeting_or_thanks(text: str) -> bool:
    t = text.lower().strip()
    if len(t) > 50:
        return False
    return bool(
        re.match(
            r"^(hi|hello|hey|thanks|thank you|bye|goodbye|ok|okay)\b[\s!.?]*$",
            t,
        )
    )


def chat(settings: Settings) -> None:
    ollama_client, collection = get_client_and_collection(settings)
    count = collection.count()
    if count == 0:
        print("Vector index is empty. Run ingest first:")
        print("  python rag_app.py ingest")
        return

    system_msg = {
        "role": "system",
        "content": (
            "You are a technical assistant for a workshop/service manual. "
            "Answer using the provided context. Prefer procedural or explanatory text over raw "
            "fault-code lists when both appear. If the context only partially covers the question, "
            "state what the manual says and what is not specified. "
            "If nothing in the context is relevant, say you do not know. "
            "Context labelled [diagram] comes from visual analysis of a page image."
        ),
    }
    messages: list[dict] = [system_msg]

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
        context, metadatas = query_context(
            ollama_client, collection, settings.embed_model, question, settings.top_k
        )
        t_retrieval = time.perf_counter() - t_retrieval_start
        if not context:
            print("\nAssistant: I could not find relevant context in the indexed PDFs.")
            continue

        messages.append({
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question: {question}\n"
                "Answer clearly and concisely. Do not repeat the same sentence."
            ),
        })

        t_gen_start = time.perf_counter()
        response = ollama_client.chat(
            model=settings.chat_model,
            messages=messages,
            options={"temperature": 0.35, "repeat_penalty": 1.15},
        )
        t_generation = time.perf_counter() - t_gen_start
        t_total = time.perf_counter() - t_total_start

        answer = response.message.content
        messages.append({"role": "assistant", "content": answer})

        # Trim history: keep system message + last _MAX_HISTORY_TURNS turn pairs
        if len(messages) > 1 + _MAX_HISTORY_TURNS * 2:
            messages = [messages[0]] + messages[-(_MAX_HISTORY_TURNS * 2):]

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
            chunk_type = metadata.get("type", "text")
            tag = " [diagram]" if chunk_type == "vision" else ""
            print(
                f"- {metadata.get('source', 'unknown')} page {metadata.get('page', '?')} "
                f"(chunk {metadata.get('chunk', '?')}){tag}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple local PDF RAG with Ollama + Chroma.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDFs into vector store.")
    ingest_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete existing vectors before ingesting.",
    )
    ingest_parser.add_argument(
        "--vision",
        action="store_true",
        help=(
            "Caption each page with a vision LLM and store as additional chunks. "
            "Requires poppler on PATH and a vision model pulled in Ollama (default: llava). "
            "Significantly slower than text-only ingestion."
        ),
    )

    subparsers.add_parser("chat", help="Start interactive CLI chat.")
    return parser.parse_args()


def main() -> int:
    settings = load_settings()
    args = parse_args()

    try:
        if args.command == "ingest":
            ingest(settings, rebuild=args.rebuild, vision=args.vision)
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
