"""Promote matching siblings to their persisted parent context."""

from collections import defaultdict
from collections.abc import Container, Iterable
from uuid import UUID

from app.ports.rag import RagRepositoryPort
from app.services.rag.models import Chunk, ChunkHierarchy, SearchHit


async def merge_parent_contexts(
    hits: list[SearchHit], repository: RagRepositoryPort, max_parent_tokens: int
) -> list[SearchHit]:
    """Merge a strict majority of direct children; keep original leaf evidence.

    Similarity remains the maximum matching leaf cosine score, not a fabricated
    embedding score for the parent. A failed/missing link leaves the hit intact.
    """
    current = {hit.chunk_id: hit for hit in hits}
    parents, links = await _load_ancestors(hits, repository)
    promoted: set[UUID] = set()
    # A promoted parent can complete the majority of its own parent: go on until
    # nothing changes.
    while promotions := [
        (parents[parent_id], children)
        for parent_id, children in _group_by_parent(current.values()).items()
        if parent_id in parents
        and parent_id not in promoted
        and _can_replace(parents[parent_id], children, links, max_parent_tokens)
    ]:
        for parent, children in promotions:
            for child in children:
                del current[child.chunk_id]
            current[parent.id] = _promote(parent, children)
            promoted.add(parent.id)
    return sorted(
        _remove_overlaps(current, links),
        key=lambda hit: (-hit.similarity_score, str(hit.document_id), hit.chunk_index),
    )


def _group_by_parent(hits: Iterable[SearchHit]) -> dict[UUID, list[SearchHit]]:
    """Gather the hits that name the same direct parent."""
    groups: dict[UUID, list[SearchHit]] = defaultdict(list)
    for hit in hits:
        if hit.hierarchy and hit.hierarchy.parent_id:
            groups[hit.hierarchy.parent_id].append(hit)
    return groups


def _can_replace(
    parent: Chunk,
    children: list[SearchHit],
    links: dict[UUID, UUID],
    max_parent_tokens: int,
) -> bool:
    """Whether most children of this parent match and its text is short enough."""
    hierarchy = parent.hierarchy
    return (
        hierarchy is not None
        and 0 < hierarchy.token_count <= max_parent_tokens
        and all(links.get(child.chunk_id) == parent.id for child in children)
        and len(children) > len(hierarchy.child_ids) / 2
    )


def _promote(parent: Chunk, children: list[SearchHit]) -> SearchHit:
    """Answer with the parent's text, on the evidence of its best child."""
    best = max(children, key=lambda child: child.similarity_score)
    return SearchHit(
        document_id=parent.document_id,
        document_title=best.document_title,
        chunk_id=parent.id,
        chunk_content=parent.content,
        media_type=parent.media_type,
        chunk_index=parent.chunk_index,
        similarity_score=best.similarity_score,
        score_type="max_leaf_cosine",
        metadata={**parent.metadata, **best.document_metadata},
        document_metadata=best.document_metadata,
        hierarchy=parent.hierarchy,
        matched_chunk_ids=_evidence(children),
    )


def _evidence(hits: Iterable[SearchHit]) -> list[UUID]:
    """The leaves behind these hits, each of them once and in order."""
    return list(
        dict.fromkeys(
            leaf_id
            for hit in hits
            for leaf_id in hit.matched_chunk_ids or [hit.chunk_id]
        )
    )


async def _load_ancestors(
    hits: list[SearchHit], repository: RagRepositoryPort
) -> tuple[dict[UUID, Chunk], dict[UUID, UUID]]:
    """Batch only selected-hit ancestry; each valid step strictly reduces level."""
    parents: dict[UUID, Chunk] = {}
    links: dict[UUID, UUID] = {}
    attempted: set[UUID] = set()
    frontier: dict[UUID, tuple[UUID, ChunkHierarchy]] = {
        hit.chunk_id: (hit.document_id, hit.hierarchy)
        for hit in hits
        if hit.hierarchy is not None
    }
    while frontier:
        missing = {
            info.parent_id for _, info in frontier.values() if info.parent_id
        } - attempted
        if missing:
            parents.update(
                {node.id: node for node in await repository.get_chunks(list(missing))}
            )
            attempted.update(missing)
        following: dict[UUID, tuple[UUID, ChunkHierarchy]] = {}
        for child_id, (document_id, info) in frontier.items():
            parent = parents.get(info.parent_id)
            parent_info = parent.hierarchy if parent is not None else None
            # ``parent_info`` without children is the ``parent.is_leaf`` case.
            if (
                parent is None
                or parent_info is None
                or not parent_info.child_ids
                or parent.document_id != document_id
                or child_id not in parent_info.child_ids
                or info.level != parent_info.level + 1
            ):
                continue
            links[child_id] = parent.id
            if parent.id not in links:
                following[parent.id] = (parent.document_id, parent_info)
        frontier = following
    return parents, links


def _remove_overlaps(
    current: dict[UUID, SearchHit], links: dict[UUID, UUID]
) -> list[SearchHit]:
    """Fold remaining hits into selected ancestors along validated links only."""
    results = dict(current)
    for chunk_id, hit in current.items():
        selected_id = _highest_selected_ancestor(chunk_id, current, links)
        if selected_id is None:
            continue
        selected = results[selected_id]
        results[selected_id] = selected.model_copy(
            update={
                "similarity_score": max(
                    selected.similarity_score, hit.similarity_score
                ),
                "matched_chunk_ids": _evidence([selected, hit]),
            }
        )
        del results[chunk_id]
    return list(results.values())


def _highest_selected_ancestor(
    chunk_id: UUID, selected: Container[UUID], links: dict[UUID, UUID]
) -> UUID | None:
    """Climb the validated links and keep the last ancestor among the results."""
    highest = None
    while chunk_id in links:
        chunk_id = links[chunk_id]
        if chunk_id in selected:
            highest = chunk_id
    return highest
