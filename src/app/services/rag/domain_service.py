"""The domains that documents can belong to."""

from app.ports.rag import RagUnitOfWork
from app.services.rag.models import DomainRecord
from app.utils.error import DuplicateDomainError


class DomainService:
    """Create, describe and delete domains, one transaction per call."""

    def __init__(self, uow: RagUnitOfWork):
        self._uow = uow

    async def create_domain(
        self, name: str, keywords: str | None = None
    ) -> DomainRecord:
        """Create an empty domain.

        Raises:
            DuplicateDomainError: The domain exists already.
        """
        domain = DomainRecord(name=name, keywords=keywords)
        if not await self._uow.rag.create_domain(domain):
            raise DuplicateDomainError(details={"domain": domain.name})
        await self._uow.commit()
        return domain

    async def describe_domain(self, name: str, keywords: str | None) -> DomainRecord:
        """Replace the keywords of a domain, or remove them with None.

        Raises:
            DomainNotFoundError: The domain does not exist.
        """
        domain = await self._uow.rag.describe_domain(name, keywords)
        await self._uow.commit()
        return domain

    async def delete_domain(self, name: str) -> None:
        """Delete a domain; its documents are never deleted with it.

        Raises:
            DomainNotFoundError: The domain does not exist.
            DomainNotEmptyError: It still has documents.
        """
        await self._uow.rag.delete_domain(name)
        await self._uow.commit()
