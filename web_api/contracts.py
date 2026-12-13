from __future__ import annotations

from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Launch(Input):
    code: str = Field(min_length=24, max_length=150)


class Through(Input):
    volume_index: int = Field(strict=True, ge=1)
    chapter_index: int = Field(strict=True, ge=0)


class Scope(Input):
    book: Name
    volumes: list[Annotated[int, Field(strict=True, ge=1)]] = Field(default_factory=list, max_length=999)
    through: Through | None = None

    def search_scope(self) -> dict:
        scope = {"corpora": [self.book], "volumes": {self.book: sorted(set(self.volumes))} if self.volumes else {}}
        if self.through:
            scope["through"] = self.through.model_dump()
        return scope


class EvidenceRef(Input):
    answer_id: UUID
    evidence_id: str = Field(pattern=r"^E[1-9]\d{0,4}$")


class Request(Input):
    request_id: UUID
    version: str = Field(min_length=1, max_length=100)


class Question(Request):
    question: str = Field(min_length=1, max_length=4000)
    scope: Scope
    pins: list[EvidenceRef] = Field(default_factory=list, max_length=6)


class Import(Request):
    preview_id: UUID
    overwrite: bool = False


class Export(Request):
    book: Name


class Preferences(Input):
    top_k: int = Field(strict=True, ge=1, le=10)
    expand_neighbors: bool
    analyze_query: bool
    model: str = Field(min_length=1, max_length=180, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]*$")


class Alias(Input):
    alias: Name
    canonical: Name
    note: str = Field(default="", max_length=240)


class Aliases(Input):
    book: Name
    entries: list[Alias] = Field(max_length=500)
