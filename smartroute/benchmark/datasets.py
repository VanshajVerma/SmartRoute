"""Validated, content-versioned benchmark datasets."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


class DatasetItem(BaseModel):
    """One prompt. Optional references are never evaluated automatically."""

    model_config = ConfigDict(extra="forbid")

    id: str
    prompt: str
    task_type: str
    expected_output: str | None = None
    difficulty: str | None = None
    tags: list[str] = Field(default_factory=list)

    @field_validator("id", "prompt", "task_type")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class DatasetMetadata(BaseModel):
    """Caller-supplied dataset provenance, independent of the content hash."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    source: str | None = None
    license: str | None = None
    version: str | None = Field(default=None, min_length=1)
    limitations: list[str] = Field(default_factory=list)
    dataset_file: str | None = Field(default=None, min_length=1)
    prompt_count: int | None = Field(default=None, ge=0)
    task_type_counts: dict[str, Annotated[int, Field(ge=0)]] | None = None


class Dataset(BaseModel):
    """Ordered dataset; the version hashes canonical validated item content."""

    model_config = ConfigDict(extra="forbid")

    metadata: DatasetMetadata
    items: list[DatasetItem] = Field(min_length=1)

    @field_validator("items")
    @classmethod
    def unique_ids(cls, items: list[DatasetItem]) -> list[DatasetItem]:
        ids = [item.id for item in items]
        if len(set(ids)) != len(ids):
            raise ValueError("dataset IDs must be unique")
        return items

    @model_validator(mode="after")
    def validate_metadata_counts(self) -> "Dataset":
        if self.metadata.prompt_count is not None and self.metadata.prompt_count != len(
            self.items
        ):
            raise ValueError("metadata prompt_count does not match dataset")
        counts = dict(Counter(item.task_type for item in self.items))
        if (
            self.metadata.task_type_counts is not None
            and self.metadata.task_type_counts != counts
        ):
            raise ValueError("metadata task_type_counts do not match dataset")
        return self

    @property
    def version(self) -> str:
        """SHA-256 of canonical JSON; record and tag order are significant."""
        content = json.dumps(
            [item.model_dump(mode="json") for item in self.items],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(content).hexdigest()


def load_dataset(
    path: str | Path,
    *,
    metadata: DatasetMetadata | None = None,
    metadata_path: str | Path | None = None,
) -> Dataset:
    """Load JSONL and optional validated sidecar, without echoing bad inputs.

    With no explicit metadata, a ``<stem>.meta.json`` sidecar is loaded if
    present. Metadata's release version is distinct from the content hash.
    """
    source = Path(path)
    if metadata is not None and metadata_path is not None:
        raise ValueError("metadata and metadata_path are mutually exclusive")
    sidecar = (
        Path(metadata_path)
        if metadata_path is not None
        else source.with_suffix(".meta.json")
    )
    if metadata is None and (metadata_path is not None or sidecar.exists()):
        try:
            with sidecar.open(encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise ValueError("metadata must be a JSON object")
            data.setdefault("name", source.stem)
            metadata = DatasetMetadata.model_validate(data)
        except json.JSONDecodeError:
            raise ValueError("Invalid metadata JSON") from None
        except ValidationError as exc:
            errors = exc.errors(include_url=False, include_input=False)
            raise ValueError(f"Invalid metadata: {errors}") from None
    if metadata is not None and (
        metadata.dataset_file is not None and metadata.dataset_file != source.name
    ):
        raise ValueError("metadata dataset_file does not match dataset filename")
    items: list[DatasetItem] = []
    with source.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                items.append(DatasetItem.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid dataset record on line {line_number}: "
                    f"{exc.errors(include_url=False, include_input=False)}"
                ) from None
    return Dataset(metadata=metadata or DatasetMetadata(name=source.stem), items=items)
