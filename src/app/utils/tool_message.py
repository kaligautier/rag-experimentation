"""Every message that the tools return to the agent's model, in one place.

The model reads them to answer the user: they are not logs. The errors that the API
shares are in `utils/error.py`.
"""

from enum import StrEnum


class ToolAction(StrEnum):
    """What a tool was doing, to begin the message of a failure."""

    CALCULATE = "Calculation"
    CREATE_DOMAIN = "Domain creation"
    GET_CURRENT_TIME = "Current time"
    INDEX_DOCUMENT = "Document indexation"
    LIST_DOCUMENTS = "Document listing"
    LIST_DOMAINS = "Domain listing"
    SEARCH_DOCUMENTS = "Document search"


class ToolMessage(StrEnum):
    """Templates: fill one with ``ToolMessage.NAME.format(field=value)``."""

    # Failures
    FAILED = "{action} failed: {reason}"
    FAILED_UNEXPECTEDLY = "{action} failed: an unexpected error occurred"
    INVALID_DOMAIN = (
        "The domain must be a short name made of letters, digits and hyphens, such as "
        "python-ia; ood and hors-sujet are reserved"
    )
    INVALID_SESSION_DOMAIN = (
        "The domain in the session's state must be a short name made of letters, "
        "digits and hyphens, such as python-ia; ood and hors-sujet are reserved"
    )

    # list_documents
    LIMITED_TO_ANOTHER_DOMAIN = (
        "This conversation is limited to the domain '{current}': the documents of "
        "'{domain}' cannot be listed until the user changes the domain in the "
        "session's state"
    )

    # index_document
    INDEXED = "Indexed {chunk_count} chunks from '{title}', in no domain"
    INDEXED_IN_DOMAIN = (
        "Indexed {chunk_count} chunks from '{title}', in the domain '{domain}'"
    )
    REINDEXED = "Indexed '{title}' again: {chunk_count} chunks, in no domain"
    REINDEXED_IN_DOMAIN = (
        "Indexed '{title}' again: {chunk_count} chunks, in the domain '{domain}'"
    )
    ALREADY_INDEXED = "The content of '{title}' was already indexed; nothing changed"
    ALREADY_INDEXED_IN_DOMAIN = (
        "The content of '{title}' was already indexed; it is in '{domain}'"
    )

    # create_domain: without the end of these messages, a model could say that the next
    # document goes into the new domain.
    DOMAIN_CREATED = (
        "Created the empty domain '{domain}'. This conversation still uses no domain: "
        "its documents do not go into the new one until the user changes the domain in "
        "the session's state"
    )
    DOMAIN_CREATED_BESIDE_CURRENT = (
        "Created the empty domain '{domain}'. This conversation still uses the domain "
        "'{current}': its documents do not go into the new one until the user changes "
        "the domain in the session's state"
    )
    DOMAIN_CREATED_AND_USED = (
        "Created the empty domain '{domain}'. The documents indexed in this "
        "conversation go into it"
    )
