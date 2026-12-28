"""Admin routes: each one needs the admin token.

``ADK_API_TOKEN`` opens the whole API and travels in ``Authorization``; the admin token
is another secret, in a header of its own, so that both can be asked for.
"""

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Security, status
from fastapi.security import APIKeyHeader

from app.config.settings import settings
from app.dependencies import get_domain_service
from app.models.rag import (
    DeletionResponse,
    DomainDescription,
    DomainRequest,
    DomainResponse,
    DomainSummary,
)
from app.services.rag.domain_service import DomainService
from app.services.rag.models import Domain
from app.utils.error import AdminRequiredError

_admin_token = APIKeyHeader(
    name="X-Admin-Token",
    scheme_name="AdminToken",
    description="The value of ADMIN_API_TOKEN",
    auto_error=False,
)


def require_admin(
    token: Annotated[str | None, Security(_admin_token)],
) -> None:
    """Refuse a request without the admin token, and every one when none is set."""
    expected = settings.ADMIN_API_TOKEN
    if expected is None:
        raise AdminRequiredError(
            "The admin routes are closed: export ADMIN_API_TOKEN and restart the API"
        )
    # In constant time: the answer must not tell how much of the token is right.
    if token is None or not secrets.compare_digest(
        token.encode(), expected.get_secret_value().encode()
    ):
        raise AdminRequiredError()


router = APIRouter(
    prefix="/rag/admin", tags=["admin"], dependencies=[Depends(require_admin)]
)

Domains = Annotated[DomainService, Depends(get_domain_service)]


@router.post("/domains", status_code=status.HTTP_201_CREATED)
async def create_domain(request: DomainRequest, service: Domains) -> DomainResponse:
    """Create a domain that documents can then belong to."""
    domain = await service.create_domain(request.name, request.keywords)
    return DomainResponse(domain=DomainSummary.model_validate(domain))


@router.patch("/domains/{name}")
async def describe_domain(
    name: Domain, request: DomainDescription, service: Domains
) -> DomainResponse:
    """Change the keywords of a domain; its documents stay as they are."""
    domain = await service.describe_domain(name, request.keywords)
    return DomainResponse(domain=DomainSummary.model_validate(domain))


@router.delete("/domains/{name}")
async def delete_domain(name: Domain, service: Domains) -> DeletionResponse:
    """Delete a domain that has no document left."""
    await service.delete_domain(name)
    return DeletionResponse(message=f"Domain {name} deleted")
