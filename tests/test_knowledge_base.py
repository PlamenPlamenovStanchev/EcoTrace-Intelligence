from __future__ import annotations

from pathlib import Path

import pytest

from src.knowledge_base import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DOCUMENT_ID,
    _length_check_tokenizer,
    KnowledgeBase,
    KnowledgeChunk,
    MANIFEST_FILE,
    PdfPage,
    build_or_load_knowledge_base,
    chunk_pages,
    deterministic_chunk_id,
    load_pdf_pages,
    validate_chunk_token_lengths,
    validate_pdf,
)


class FakePage:
    def __init__(self, text: str) -> None:
        self.text = text

    def extract_text(self) -> str:
        return self.text


class FakeReader:
    def __init__(self, pages: list[str]) -> None:
        self.pages = [FakePage(text) for text in pages]


class CharacterSplitter:
    def split_text(self, text: str) -> list[str]:
        return [text[index : index + CHUNK_SIZE] for index in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP)]


class FakeTokenizer:
    def __init__(self) -> None:
        self.truncation_removed = False
        self.padding_removed = False
        self.special_token_flags: list[bool] = []

    def no_truncation(self) -> None:
        self.truncation_removed = True

    def no_padding(self) -> None:
        self.padding_removed = True

    def encode(self, text: str, *, add_special_tokens: bool):
        self.special_token_flags.append(add_special_tokens)
        return type("Encoded", (), {"ids": ["[CLS]", *text.split(), "[SEP]"]})()


class FakeTokenizerType:
    created: list[FakeTokenizer] = []

    @classmethod
    def from_file(cls, path: str) -> FakeTokenizer:
        tokenizer = FakeTokenizer()
        cls.created.append(tokenizer)
        return tokenizer


class FakeEmbedding:
    DOWNLOAD_PATH = Path("fake-cache")
    EXTRACTED_FOLDER_NAME = "onnx"
    Tokenizer = FakeTokenizerType

    def __init__(self) -> None:
        self.download_calls = 0
        self.tokenizer = FakeTokenizer()

    def _download_model_if_not_exists(self) -> None:
        self.download_calls += 1

    def max_tokens(self) -> int:
        return 256


class FakeCollection:
    def __init__(self) -> None:
        self.add_calls = 0
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
        self.fail_add = False

    def add(self, *, ids, documents, metadatas) -> None:
        if self.fail_add:
            raise RuntimeError("simulated add failure")
        self.add_calls += 1
        self.ids = ids
        self.documents = documents
        self.metadatas = metadatas

    def count(self) -> int:
        return len(self.documents)

    def query(self, *, query_texts, n_results):
        if not self.documents:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        return {"documents": [self.documents[:n_results]], "metadatas": [self.metadatas[:n_results]], "distances": [[0.25]]}


class FakeClient:
    def __init__(self) -> None:
        self.collection = FakeCollection()
        self.deleted = 0

    def get_collection(self, name, *, embedding_function):
        assert name == COLLECTION_NAME
        return self.collection

    def get_or_create_collection(self, name, *, embedding_function):
        assert name == COLLECTION_NAME
        return self.collection

    def delete_collection(self, name):
        self.deleted += 1


def test_pdf_validation_and_extractable_text(tmp_path: Path) -> None:
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(b"fake")
    assert validate_pdf(pdf) == pdf
    pages = load_pdf_pages(pdf, reader_factory=lambda _: FakeReader(["Cover", "Page one", ""]))
    assert [(page.pdf_page, page.printed_page) for page in pages] == [(1, 0), (2, 1)]
    with pytest.raises(FileNotFoundError):
        validate_pdf(tmp_path / "missing.pdf")
    with pytest.raises(ValueError, match="no extractable text"):
        load_pdf_pages(pdf, reader_factory=lambda _: FakeReader([""]))


def test_chunking_metadata_and_deterministic_ids() -> None:
    chunks = chunk_pages([PdfPage(1, 0, "a" * 900)], source="source.pdf", splitter=CharacterSplitter())
    assert len(chunks) == 2
    assert chunks[0].metadata == {
        "source": "source.pdf", "document_id": DOCUMENT_ID, "pdf_page": 1, "printed_page": 0, "chunk_id": chunks[0].chunk_id
    }
    assert deterministic_chunk_id(document_id=DOCUMENT_ID, pdf_page=1, chunk_number=1, text="same") == deterministic_chunk_id(document_id=DOCUMENT_ID, pdf_page=1, chunk_number=1, text="same")
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_token_limit_rejects_oversized_chunk() -> None:
    embedding = FakeEmbedding()
    chunk = KnowledgeChunk("chunk", "word " * 257, {})
    with pytest.raises(ValueError, match="tokenizer limit"):
        validate_chunk_token_lengths([chunk], embedding)
    length_tokenizer = FakeTokenizerType.created[-1]
    assert embedding.download_calls == 1
    assert length_tokenizer.truncation_removed
    assert length_tokenizer.padding_removed
    assert length_tokenizer.special_token_flags == [True]
    assert not embedding.tokenizer.truncation_removed
    assert not embedding.tokenizer.padding_removed


def test_real_tokenizer_validation_is_untruncated_unpadded_and_isolated(tmp_path: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "short": 3, "word": 4}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tokenizer.enable_truncation(max_length=4)
    tokenizer.enable_padding(length=6, pad_id=0, pad_token="[UNK]")
    model_directory = tmp_path / "onnx"
    model_directory.mkdir()
    tokenizer.save(str(model_directory / "tokenizer.json"))

    class RealTokenizerEmbedding:
        def __init__(self) -> None:
            self.tokenizer = tokenizer
            self.download_calls = 0

        def _download_model_if_not_exists(self) -> None:
            self.download_calls += 1

        def max_tokens(self) -> int:
            return 4

    RealTokenizerEmbedding.DOWNLOAD_PATH = tmp_path
    RealTokenizerEmbedding.EXTRACTED_FOLDER_NAME = "onnx"
    RealTokenizerEmbedding.Tokenizer = Tokenizer
    embedding = RealTokenizerEmbedding()
    length_tokenizer = _length_check_tokenizer(embedding)
    assert len(length_tokenizer.encode("short", add_special_tokens=True).ids) == 3
    assert len(embedding.tokenizer.encode("short", add_special_tokens=True).ids) == 6
    assert len(length_tokenizer.encode("word word word word word", add_special_tokens=True).ids) == 7
    with pytest.raises(ValueError, match="tokenizer limit"):
        validate_chunk_token_lengths([KnowledgeChunk("oversized", "word " * 5, {})], embedding)
    original_oversized = embedding.tokenizer.encode("word " * 5, add_special_tokens=True)
    assert len(original_oversized.ids) == 6
    assert sum(original_oversized.attention_mask) == 4
    token_dense_text = "word " * 20
    adaptive_chunks = chunk_pages(
        [PdfPage(4, 3, token_dense_text)],
        source="synthetic.pdf",
        splitter=CharacterSplitter(),
        embedding_function=embedding,
    )
    repeated_chunks = chunk_pages(
        [PdfPage(4, 3, token_dense_text)],
        source="synthetic.pdf",
        splitter=CharacterSplitter(),
        embedding_function=embedding,
    )
    counting_tokenizer = _length_check_tokenizer(embedding)
    assert len(adaptive_chunks) > 1
    assert all(chunk.metadata["pdf_page"] == 4 for chunk in adaptive_chunks)
    assert all(len(counting_tokenizer.encode(chunk.text, add_special_tokens=True).ids) <= 4 for chunk in adaptive_chunks)
    assert sum(chunk.text.count("word") for chunk in adaptive_chunks) >= token_dense_text.count("word")
    assert [chunk.chunk_id for chunk in adaptive_chunks] == [chunk.chunk_id for chunk in repeated_chunks]
    assert embedding.download_calls >= 2


def test_index_creation_reuse_retrieval_and_invalid_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(b"fake handbook")
    client = FakeClient()
    monkeypatch.setattr("src.knowledge_base.load_pdf_pages", lambda _: [PdfPage(1, 0, "evidence text")])
    factory = lambda _: client
    first = build_or_load_knowledge_base(pdf, persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    assert not first.reused
    assert first.chunk_count == 1
    assert client.collection.add_calls == 1
    second = build_or_load_knowledge_base(pdf, persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    assert second.reused
    assert client.collection.add_calls == 1
    source_changed = build_or_load_knowledge_base(pdf, source="renamed-source.pdf", persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    assert not source_changed.reused
    assert client.collection.add_calls == 2
    result = second.knowledge_base.retrieve("evidence")
    assert result[0].text == "evidence text"
    assert result[0].distance == 0.25
    assert second.knowledge_base.retrieve("nothing")
    assert KnowledgeBase(FakeCollection()).retrieve("nothing") == []
    with pytest.raises(ValueError):
        second.knowledge_base.retrieve("")
    with pytest.raises(ValueError):
        second.knowledge_base.retrieve("valid", top_k=0)
    pdf.write_bytes(b"changed handbook")
    rebuilt = build_or_load_knowledge_base(pdf, persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    assert not rebuilt.reused
    assert client.collection.add_calls == 3


def test_failed_rebuild_removes_stale_manifest_after_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(b"version one")
    client = FakeClient()
    monkeypatch.setattr("src.knowledge_base.load_pdf_pages", lambda _: [PdfPage(1, 0, "evidence text")])
    factory = lambda _: client
    build_or_load_knowledge_base(pdf, persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    pdf.write_bytes(b"version two")
    client.collection.fail_add = True
    with pytest.raises(RuntimeError, match="simulated add failure"):
        build_or_load_knowledge_base(pdf, persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    assert not (tmp_path / "chroma" / MANIFEST_FILE).exists()


def test_invalid_replacement_chunks_do_not_delete_existing_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class TooSmallEmbedding(FakeEmbedding):
        def max_tokens(self) -> int:
            return 1

    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(b"version one")
    client = FakeClient()
    monkeypatch.setattr("src.knowledge_base.load_pdf_pages", lambda _: [PdfPage(1, 0, "evidence text")])
    factory = lambda _: client
    build_or_load_knowledge_base(pdf, persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    deletes_before = client.deleted
    with pytest.raises(ValueError, match="one-character chunk"):
        build_or_load_knowledge_base(pdf, source="changed-source", persist_directory=tmp_path / "chroma", client_factory=factory, embedding_function_factory=TooSmallEmbedding, splitter=CharacterSplitter())
    assert client.deleted == deletes_before


def test_missing_collection_is_ignored_but_other_delete_errors_propagate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class MissingCollectionError(Exception):
        pass

    class MissingCollectionClient(FakeClient):
        def delete_collection(self, name):
            raise MissingCollectionError(name)

    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(b"fake handbook")
    monkeypatch.setattr("src.knowledge_base.load_pdf_pages", lambda _: [PdfPage(1, 0, "evidence text")])
    monkeypatch.setattr("src.knowledge_base._missing_collection_errors", lambda: (MissingCollectionError,))
    result = build_or_load_knowledge_base(pdf, persist_directory=tmp_path / "chroma", client_factory=lambda _: MissingCollectionClient(), embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
    assert result.chunk_count == 1

    class UnexpectedDeleteClient(FakeClient):
        def delete_collection(self, name):
            raise RuntimeError("storage failure")

    with pytest.raises(RuntimeError, match="storage failure"):
        build_or_load_knowledge_base(pdf, source="changed-source", persist_directory=tmp_path / "other-chroma", client_factory=lambda _: UnexpectedDeleteClient(), embedding_function_factory=FakeEmbedding, splitter=CharacterSplitter())
