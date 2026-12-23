"""Release the clients bound to the event loop of one evaluation call.

Promptfoo keeps the Python provider process alive between cases, and every case
runs in its own ``asyncio.run`` loop. The database pool and the embeddings client
are process-wide singletons whose connections belong to the loop that opened
them: reused from the next case's loop, the LiteLLM client fails with "Event loop
is closed". Close both at the end of each call, as the API lifespan does at
shutdown; the next call opens fresh connections.
"""

from app.adapters.llm import get_embeddings_client
from app.adapters.persistence.database import close_db


async def release_loop_resources() -> None:
    try:
        await get_embeddings_client().close()
    finally:
        await close_db()
