"""Pydantic schemas for versioned article-level ingestion."""
from typing import Annotated

from pydantic import AliasChoices, BaseModel, Field, StringConstraints


NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ArticleChunk(BaseModel):
    celex_id: NonEmptyString = Field(validation_alias=AliasChoices("celex_id", "celex"))
    article_number: NonEmptyString = Field(
        validation_alias=AliasChoices("article_number", "article")
    )
    title: NonEmptyString
    text: NonEmptyString
    corpus_version: NonEmptyString = "v1"
