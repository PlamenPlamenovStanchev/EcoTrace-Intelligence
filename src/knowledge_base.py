"""Reusable, local PDF knowledge base for the EPA citizen-science handbook."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


DOCUMENT_ID = "EPA-206-B-18-001"
COLLECTION_NAME = "ecotrace_epa_handbook_v1"
DEFAULT_PERSIST_DIRECTORY = Path(".local/chroma")
DEFAULT_TOP_K = 4
MAX_PDF_BYTES = 10 * 1024 * 1024
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
MANIFEST_FILE = "ecotrace_epa_handbook_v1.manifest.json"
INDEX_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class PdfPage:
    """Extracted page text with both source numbering schemes."""

    pdf_page: int
    printed_page: int
    text: str


@dataclass(frozen=True)
class KnowledgeChunk:
    """A chunk ready for insertion into Chroma."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]


@dataclass(frozen=True)
class RetrievalResult:
    """One semantic-retrieval result."""

    text: str
    metadata: dict[str, Any]
    distance: float


@dataclass(frozen=True)
class IndexBuildResult:
    """The usable index and whether its existing embeddings were reused."""

    knowledge_base: "KnowledgeBase"
    reused: bool
    chunk_count: int


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _printed_page(pdf_page: int) -> int:
    """Map the cover to 0 and following PDF pages to printed-page numbers."""
    return max(pdf_page - 1, 0)


def _pypdf_reader(path: Path) -> Any:
    try:
        from pypdf import PdfReader
    except ImportError as error:  # pragma: no cover - depends on runtime setup
        raise RuntimeError("pypdf is required to load the knowledge-base PDF.") from error
    return PdfReader(str(path))


def validate_pdf(pdf_path: str | Path, *, max_bytes: int = MAX_PDF_BYTES) -> Path:
    """Validate an existing, non-empty PDF source before parsing it."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF source does not exist: {path}")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")
    size = path.stat().st_size
    if size == 0:
        raise ValueError("PDF source is empty.")
    if size > max_bytes:
        raise ValueError(f"PDF source is {size} bytes, exceeding the {max_bytes}-byte limit.")
    return path


def load_pdf_pages(
    pdf_path: str | Path,
    *,
    reader_factory: Callable[[Path], Any] = _pypdf_reader,
) -> list[PdfPage]:
    """Load extractable text page-by-page with deterministic page metadata."""
    path = validate_pdf(pdf_path)
    reader = reader_factory(path)
    pages: list[PdfPage] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(PdfPage(page_number, _printed_page(page_number), text))
    if not pages:
        raise ValueError("PDF contains no extractable text.")
    return pages


def _text_splitter() -> Any:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as error:  # pragma: no cover - depends on runtime setup
        raise RuntimeError("langchain-text-splitters is required to chunk PDF text.") from error
    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def deterministic_chunk_id(
    *, document_id: str, pdf_page: int, chunk_number: int, text: str
) -> str:
    """Create a stable ID that changes when source text or its location changes."""
    if not document_id or pdf_page < 1 or chunk_number < 1 or not text:
        raise ValueError("document_id, positive page/chunk numbers, and text are required.")
    identity = f"{document_id}|{pdf_page}|{chunk_number}|{text}".encode("utf-8")
    return f"{document_id}-p{pdf_page:03d}-c{chunk_number:03d}-{sha256(identity).hexdigest()[:16]}"


def chunk_pages(
    pages: Iterable[PdfPage],
    *,
    source: str,
    document_id: str = DOCUMENT_ID,
    splitter: Any | None = None,
    embedding_function: Any | None = None,
) -> list[KnowledgeChunk]:
    """Split pages and adapt final chunks to an embedding tokenizer when supplied."""
    if not source:
        raise ValueError("source is required.")
    if not document_id:
        raise ValueError("document_id is required.")
    splitter = splitter or _text_splitter()
    page_segments: list[tuple[PdfPage, str]] = []
    for page in pages:
        for text in splitter.split_text(page.text):
            cleaned_text = text.strip()
            if not cleaned_text:
                continue
            page_segments.append((page, cleaned_text))

    if embedding_function is not None:
        token_limit = _embedding_token_limit(embedding_function)
        tokenizer = _length_check_tokenizer(embedding_function)
        page_segments = [
            (page, segment)
            for page, text in page_segments
            for segment in _adapt_text_to_token_limit(text, tokenizer, token_limit)
        ]

    chunks: list[KnowledgeChunk] = []
    chunk_numbers: dict[int, int] = {}
    for page, cleaned_text in page_segments:
        chunk_number = chunk_numbers.get(page.pdf_page, 0) + 1
        chunk_numbers[page.pdf_page] = chunk_number
        chunk_id = deterministic_chunk_id(
            document_id=document_id,
            pdf_page=page.pdf_page,
            chunk_number=chunk_number,
            text=cleaned_text,
        )
        chunks.append(
            KnowledgeChunk(
                chunk_id=chunk_id,
                text=cleaned_text,
                metadata={
                    "source": source,
                    "document_id": document_id,
                    "pdf_page": page.pdf_page,
                    "printed_page": page.printed_page,
                    "chunk_id": chunk_id,
                },
            )
        )
    if not chunks:
        raise ValueError("No non-empty chunks were created from extractable PDF text.")
    return chunks


def _onnx_embedding_function() -> Any:
    try:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    except ImportError as error:  # pragma: no cover - depends on runtime setup
        raise RuntimeError("chromadb is required to create the knowledge-base index.") from error
    return ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])


def _length_check_tokenizer(embedding_function: Any) -> Any:
    """Create an unpadded, untruncated tokenizer without changing Chroma's tokenizer."""
    downloader = getattr(embedding_function, "_download_model_if_not_exists", None)
    tokenizer_type = getattr(embedding_function, "Tokenizer", None)
    download_path = getattr(embedding_function, "DOWNLOAD_PATH", None)
    extracted_folder = getattr(embedding_function, "EXTRACTED_FOLDER_NAME", None)
    if not callable(downloader) or tokenizer_type is None or not download_path or not extracted_folder:
        raise RuntimeError("A Chroma ONNXMiniLM_L6_V2 embedding function is required.")
    downloader()
    tokenizer_file = Path(download_path) / extracted_folder / "tokenizer.json"
    tokenizer = tokenizer_type.from_file(str(tokenizer_file))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def _embedding_token_limit(embedding_function: Any) -> int:
    max_tokens = getattr(embedding_function, "max_tokens", None)
    token_limit = max_tokens() if callable(max_tokens) else None
    if not isinstance(token_limit, int) or token_limit <= 0:
        raise RuntimeError("ONNX embedding max_tokens() must return a positive integer.")
    return token_limit


def _adapt_text_to_token_limit(text: str, tokenizer: Any, token_limit: int) -> list[str]:
    """Recursively halve oversized text with overlap until each tokenized segment fits."""
    token_count = len(tokenizer.encode(text, add_special_tokens=True).ids)
    if token_count <= token_limit:
        return [text]
    if len(text) <= 1:
        raise ValueError("A one-character chunk exceeds the embedding tokenizer limit.")

    segment_size = max(1, len(text) // 2)
    overlap = min(CHUNK_OVERLAP, segment_size // 4)
    step = segment_size - overlap
    segments = [text[start : start + segment_size] for start in range(0, len(text), step)]
    if len(segments) == 1 or any(segment == text for segment in segments):
        raise ValueError("Cannot reduce an oversized chunk without discarding content.")
    return [
        adapted
        for segment in segments
        for adapted in _adapt_text_to_token_limit(segment, tokenizer, token_limit)
    ]


def validate_chunk_token_lengths(chunks: Sequence[KnowledgeChunk], embedding_function: Any) -> None:
    """Reject chunks that exceed Chroma's ONNX limit without truncation or padding."""
    token_limit = _embedding_token_limit(embedding_function)
    tokenizer = _length_check_tokenizer(embedding_function)
    oversized = [
        chunk.chunk_id
        for chunk in chunks
        if len(tokenizer.encode(chunk.text, add_special_tokens=True).ids) > token_limit
    ]
    if oversized:
        raise ValueError(f"Chunks exceed the embedding tokenizer limit ({token_limit}): {', '.join(oversized)}")


def _index_configuration(source: str) -> dict[str, Any]:
    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "collection": COLLECTION_NAME,
        "embedding": "ONNXMiniLM_L6_V2",
        "providers": ["CPUExecutionProvider"],
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "adaptive_chunking": {
            "policy": "recursive_character_halving_with_overlap",
            "tokenizer": "isolated_onnx",
            "include_special_tokens": True,
            "overlap_characters": CHUNK_OVERLAP,
        },
        "document_id": DOCUMENT_ID,
        "source": source,
    }


def _manifest_path(persist_directory: Path) -> Path:
    return persist_directory / MANIFEST_FILE


def _read_manifest(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read knowledge-base manifest: {path}") from error


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _persistent_client(persist_directory: Path) -> Any:
    try:
        import chromadb
    except ImportError as error:  # pragma: no cover - depends on runtime setup
        raise RuntimeError("chromadb is required to create the knowledge-base index.") from error
    return chromadb.PersistentClient(path=str(persist_directory))


def _missing_collection_errors() -> tuple[type[Exception], ...]:
    """Return Chroma's explicit missing-collection exception lazily."""
    try:
        from chromadb.errors import NotFoundError
    except ImportError:  # pragma: no cover - only used by dependency-free test doubles
        return (LookupError,)
    return (NotFoundError,)


class KnowledgeBase:
    """Thin retrieval wrapper around the EPA handbook Chroma collection."""

    def __init__(self, collection: Any) -> None:
        self._collection = collection

    def retrieve(self, query: str, *, top_k: int = DEFAULT_TOP_K) -> list[RetrievalResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        response = self._collection.query(query_texts=[query.strip()], n_results=top_k)
        documents = (response.get("documents") or [[]])[0] or []
        metadatas = (response.get("metadatas") or [[]])[0] or []
        distances = (response.get("distances") or [[]])[0] or []
        return [
            RetrievalResult(text=document, metadata=metadata or {}, distance=float(distance))
            for document, metadata, distance in zip(documents, metadatas, distances, strict=True)
        ]


def build_or_load_knowledge_base(
    pdf_path: str | Path,
    *,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    source: str | None = None,
    client_factory: Callable[[Path], Any] = _persistent_client,
    embedding_function_factory: Callable[[], Any] = _onnx_embedding_function,
    splitter: Any | None = None,
) -> IndexBuildResult:
    """Build once or reuse only a manifest-compatible local Chroma index."""
    path = validate_pdf(pdf_path)
    source = source or str(path)
    index_directory = Path(persist_directory)
    index_directory.mkdir(parents=True, exist_ok=True)
    pdf_hash = _sha256_file(path)
    configuration = _index_configuration(source)
    expected_manifest = {
        "pdf_sha256": pdf_hash,
        "source_metadata": {"source": source, "document_id": DOCUMENT_ID},
        "configuration": configuration,
    }
    manifest_path = _manifest_path(index_directory)
    manifest = _read_manifest(manifest_path)
    client = client_factory(index_directory)
    embedding_function = embedding_function_factory()

    if manifest == expected_manifest:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=embedding_function)
        return IndexBuildResult(KnowledgeBase(collection), reused=True, chunk_count=collection.count())

    # Validate replacement data before touching an existing, incompatible index.
    pages = load_pdf_pages(path)
    chunks = chunk_pages(pages, source=source, splitter=splitter, embedding_function=embedding_function)
    validate_chunk_token_lengths(chunks, embedding_function)

    # Remove the stale authorization before deleting/rebuilding the collection.
    manifest_path.unlink(missing_ok=True)

    # A changed PDF/configuration or an untracked collection is never reused.
    try:
        client.delete_collection(COLLECTION_NAME)
    except _missing_collection_errors():
        pass

    collection = client.get_or_create_collection(COLLECTION_NAME, embedding_function=embedding_function)
    collection.add(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[chunk.metadata for chunk in chunks],
    )
    _write_manifest(manifest_path, expected_manifest)
    return IndexBuildResult(KnowledgeBase(collection), reused=False, chunk_count=len(chunks))
