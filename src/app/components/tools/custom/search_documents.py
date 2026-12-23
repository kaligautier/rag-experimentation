"""Tool for searching documents in the RAG system."""

import logging

from google.adk.tools import ToolContext
from pydantic import ValidationError

from app.components.tools.custom._errors import tool_error_result
from app.dependencies import open_interrogation_service
from app.models.rag import SearchResponse
from app.services.rag.models import MediaType, SearchParameters
from app.utils.error import InvalidInputError

logger = logging.getLogger(__name__)


async def search_documents(
    query: str,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
    hierarchical: bool = True,
    embedding_dimensions: int | None = None,
    tool_context: ToolContext | None = None,
) -> dict:
    """Search the indexed documents. Call it before answering a question about facts.

    Args:
        query: What to look for, as a question or key words
        top_k: Number of results to return; leave it out for the configured number
        similarity_threshold: Minimum similarity score; leave it out as well
        hierarchical: Include parent context when a majority of children match
        embedding_dimensions: MRL prefix size; defaults to the stored dimension
        tool_context: ADK tool context

    Returns:
        Dictionary with search results
    """
    try:
        logger.info("Searching documents with a query of %d characters", len(query))
        parameters = _search_parameters(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            # The agent answers from passages: it cannot see an image or hear a voice
            # note, of which a result only holds the title.
            media_type=MediaType.TEXT,
            hierarchical=hierarchical,
            embedding_dimensions=embedding_dimensions,
        )
        async with open_interrogation_service() as service:
            hits = await service.search(parameters)
        return SearchResponse.of(parameters, hits).model_dump(
            mode="json", exclude={"results": {"__all__": {"media_type"}}}
        )
    except Exception as e:
        return tool_error_result(e, "Document search", logger)


def _search_parameters(**arguments: object) -> SearchParameters:
    """Leave the default of each argument the model did not set.

    A wrong one is named in the error, so that the model can correct its call.
    """
    given = {name: value for name, value in arguments.items() if value is not None}
    try:
        return SearchParameters.model_validate(given)
    except ValidationError as error:
        raise InvalidInputError(
            "; ".join(
                f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}"
                for problem in error.errors(include_url=False)
            )
        ) from error
