"""Creating and deleting domains, each in one transaction."""

import pytest

from app.services.rag.domain_service import DomainService
from app.utils.error import DomainNotEmptyError, DuplicateDomainError
from test.unit.fakes import fake_unit_of_work


async def should_commit_a_new_domain_under_its_lowercase_name():
    uow = fake_unit_of_work()
    uow.rag.create_domain.return_value = True

    domain = await DomainService(uow).create_domain("GR20")

    assert (domain.name, domain.document_count, domain.chunk_count) == ("gr20", 0, 0)
    uow.rag.create_domain.assert_awaited_once_with(domain)
    uow.commit.assert_awaited_once()


async def should_refuse_to_create_a_domain_twice():
    uow = fake_unit_of_work()
    uow.rag.create_domain.return_value = False
    service = DomainService(uow)

    with pytest.raises(DuplicateDomainError) as error:
        await service.create_domain("gr20")

    assert error.value.details == {"domain": "gr20"}
    uow.commit.assert_not_awaited()


async def should_commit_nothing_when_the_domain_still_has_documents():
    uow = fake_unit_of_work()
    uow.rag.delete_domain.side_effect = DomainNotEmptyError()
    service = DomainService(uow)

    with pytest.raises(DomainNotEmptyError):
        await service.delete_domain("gr20")

    uow.commit.assert_not_awaited()
