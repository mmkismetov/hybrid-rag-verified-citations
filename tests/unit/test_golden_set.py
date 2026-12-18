import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
GOLDEN_SET_PATH = REPO_ROOT / "eval" / "golden_set.json"

ALLOWED_ROLES = {"public", "employee", "admin", "finance"}
ROLE_ACCESS_MATRIX: dict[str, set[str]] = {
    "public": {"public"},
    "employee": {"public", "employee"},
    "admin": {"public", "employee", "admin"},
    "finance": {"public", "employee", "finance"},
}


class ManifestDocument(BaseModel):
    doc_id: str = Field(min_length=1)
    file: str = Field(min_length=1)
    title: str = Field(min_length=1)
    acl_role: Literal["public", "employee", "admin", "finance"]
    version: str = Field(min_length=1)


class Manifest(BaseModel):
    documents: list[ManifestDocument]


class GoldenItem(BaseModel):
    id: str = Field(min_length=1)
    category: Literal["answerable", "unanswerable", "acl_restricted"]
    query: str = Field(min_length=1)
    acl_role: Literal["public", "employee", "admin", "finance"]
    expected_abstain: bool
    expected_doc_id: str | None = None
    expected_quote: str | None = None
    restricted_doc_id: str | None = None

    @model_validator(mode="after")
    def validate_item_invariants(self) -> "GoldenItem":
        if self.category == "answerable":
            if self.expected_abstain:
                raise ValueError(f"{self.id}: answerable item must have expected_abstain=False")
            if not self.expected_doc_id or not self.expected_quote:
                raise ValueError(
                    f"{self.id}: answerable item requires expected_doc_id and expected_quote"
                )
        else:
            if not self.expected_abstain:
                raise ValueError(f"{self.id}: {self.category} item must have expected_abstain=True")
            if self.expected_doc_id is not None or self.expected_quote is not None:
                raise ValueError(
                    f"{self.id}: abstaining item must not set expected_doc_id or expected_quote"
                )
        if self.category == "acl_restricted" and not self.restricted_doc_id:
            raise ValueError(f"{self.id}: acl_restricted item must set restricted_doc_id")
        return self


class GoldenSet(BaseModel):
    version: str = Field(min_length=1)
    items: list[GoldenItem]


def load_manifest() -> Manifest:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return Manifest.model_validate(raw)


def load_golden_set() -> GoldenSet:
    raw = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    return GoldenSet.model_validate(raw)


def test_manifest_documents_exist_and_cover_acl_roles() -> None:
    manifest = load_manifest()
    assert len(manifest.documents) == 6

    doc_ids = [doc.doc_id for doc in manifest.documents]
    assert len(doc_ids) == len(set(doc_ids)), "doc_id values in manifest must be unique"

    restricted_docs = [doc for doc in manifest.documents if doc.acl_role in {"admin", "finance"}]
    non_restricted_docs = [
        doc for doc in manifest.documents if doc.acl_role in {"public", "employee"}
    ]
    assert len(restricted_docs) >= 2, "Need at least 2 restricted (admin/finance) docs"
    assert len(non_restricted_docs) >= 2, "Need public/employee docs in corpus"

    for doc in manifest.documents:
        doc_path = REPO_ROOT / doc.file
        assert doc_path.is_file(), f"Missing corpus file: {doc.file}"
        content = doc_path.read_text(encoding="utf-8")
        assert content.strip(), f"Corpus file is empty: {doc.file}"


def test_golden_set_counts_and_unique_ids() -> None:
    golden = load_golden_set()
    assert 18 <= len(golden.items) <= 24

    item_ids = [item.id for item in golden.items]
    assert len(item_ids) == len(set(item_ids)), "Golden set item IDs must be unique"

    answerable = [item for item in golden.items if item.category == "answerable"]
    unanswerable = [item for item in golden.items if item.category == "unanswerable"]
    acl_restricted = [item for item in golden.items if item.category == "acl_restricted"]

    assert len(answerable) >= 10
    assert len(unanswerable) >= 4
    assert len(acl_restricted) >= 3


def test_answerable_quotes_exist_verbatim_with_exact_offsets_and_valid_acl() -> None:
    manifest = load_manifest()
    golden = load_golden_set()

    docs_by_id = {doc.doc_id: doc for doc in manifest.documents}
    contents_by_id = {
        doc.doc_id: (REPO_ROOT / doc.file).read_text(encoding="utf-8")
        for doc in manifest.documents
    }

    for item in golden.items:
        if item.category != "answerable":
            continue

        assert item.expected_doc_id in docs_by_id, f"{item.id}: unknown doc_id {item.expected_doc_id}"
        target_doc = docs_by_id[item.expected_doc_id]
        content = contents_by_id[item.expected_doc_id]
        quote = item.expected_quote
        assert quote is not None

        # Verify caller ACL is permitted to access target document
        allowed_doc_roles = ROLE_ACCESS_MATRIX[item.acl_role]
        assert target_doc.acl_role in allowed_doc_roles, (
            f"{item.id}: caller role '{item.acl_role}' cannot access doc '{target_doc.doc_id}' "
            f"(acl_role='{target_doc.acl_role}')"
        )

        # Verify verbatim substring exists and compute exact character offsets
        start_offset = content.find(quote)
        assert start_offset != -1, (
            f"{item.id}: quote not found verbatim in {target_doc.file}: {quote!r}"
        )
        end_offset = start_offset + len(quote)
        assert 0 <= start_offset < end_offset <= len(content)
        assert content[start_offset:end_offset] == quote


def test_acl_restricted_and_unanswerable_entries() -> None:
    manifest = load_manifest()
    golden = load_golden_set()
    docs_by_id = {doc.doc_id: doc for doc in manifest.documents}

    for item in golden.items:
        if item.category == "acl_restricted":
            assert item.acl_role == "employee"
            assert item.expected_abstain is True
            assert item.restricted_doc_id in docs_by_id
            restricted_doc = docs_by_id[item.restricted_doc_id]
            assert restricted_doc.acl_role in {"admin", "finance"}
            assert restricted_doc.acl_role not in ROLE_ACCESS_MATRIX[item.acl_role]
        elif item.category == "unanswerable":
            assert item.expected_abstain is True
            assert item.expected_doc_id is None
            assert item.expected_quote is None
