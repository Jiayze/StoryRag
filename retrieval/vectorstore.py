from __future__ import annotations

from pathlib import Path
from threading import Event

from langchain_chroma import Chroma

from core import get_logger
from storage.vector_repo import (
    ChromaRepository,
    CollectionInfo,
    close_chroma_client as close_chroma_client,
    close_vector_db as close_vector_db,
    embed_query_once as embed_query_once,
    similarity_search_by_embedding as similarity_search_by_embedding,
    similarity_search_with_score_by_embedding as similarity_search_with_score_by_embedding,
)

from .config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_DIR,
    COLLECTION_CONFIGURATION,
    COLLECTION_METADATA as COLLECTION_METADATA,
    embedding_collection_metadata,
)
from .embedding import get_embedding_model

logger = get_logger(__name__)


def read_collection_info(
    persist_directory: str | Path | None = None,
    *,
    collection_name: str | None = None,
) -> CollectionInfo:
    return ChromaRepository.inspect_collection(
        Path(persist_directory if persist_directory is not None else CHROMA_DB_DIR),
        collection_name or CHROMA_COLLECTION_NAME,
    )


def load_vector_db(persist_directory: str | None = None, *, cancel_event: Event | None = None) -> Chroma:
    return ChromaRepository.open(
        Path(persist_directory if persist_directory is not None else CHROMA_DB_DIR),
        CHROMA_COLLECTION_NAME,
        COLLECTION_CONFIGURATION,
        embedding_collection_metadata,
        lambda metadata: get_embedding_model(cancel_event=cancel_event, collection_metadata=metadata),
    )


def validate_embedding_configuration(db: Chroma) -> None:
    ChromaRepository(db).validate_embedding_configuration(embedding_collection_metadata())
