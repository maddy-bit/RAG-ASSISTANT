import asyncio
import random
import logging

logger = logging.getLogger(__name__)


async def retry_async(
    operation,
    max_attempts=3,
    base_delay=1.0,
    max_delay=8.0
):

    for attempt in range(1, max_attempts + 1):

        try:
            return await operation()

        except (TimeoutError, ConnectionError):

            if attempt == max_attempts:
                logger.exception(
                    "Operation failed after %s attempts",
                    max_attempts
                )
                raise

            delay = min(
                max_delay,
                base_delay * (2 ** (attempt - 1))
            )

            delay += random.uniform(0, 0.2)

            logger.warning(
                "Attempt %s failed. Retrying in %.2f seconds",
                attempt,
                delay
            )

            await asyncio.sleep(delay)