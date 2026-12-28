
import asyncio
import logging
import random
import httpx

from app.utils.service_errors import UpstreamServiceUnavailable

logger = logging.getLogger(__name__)


async def retry_http_request(
    operation,
    retryable_status_codes=frozenset(),
    max_attempts=3,
    base_delay=1.0,
    max_delay=8.0
):
    for attempt in range(1, max_attempts + 1):

        try:
            response = await operation()

            if response.status_code not in retryable_status_codes:
                response.raise_for_status()
                return response

            if attempt == max_attempts:
                raise UpstreamServiceUnavailable(
                    f"Upstream service returned HTTP {response.status_code}"
                )

            retry_after = response.headers.get("Retry-After")

            if retry_after and retry_after.isdigit():
                delay = min(float(retry_after), max_delay)
            else:
                delay = min(
                    max_delay,
                    base_delay * (2 ** (attempt - 1))
                )

            delay += random.uniform(0, 0.2)

            logger.warning(
                "HTTP %s | Attempt %s/%s | retrying in %.2fs",
                response.status_code,
                attempt,
                max_attempts,
                delay
            )

            await asyncio.sleep(delay)

        except (httpx.ConnectError, httpx.ConnectTimeout) as error:

            if attempt == max_attempts:
                logger.exception(
                    "HTTP connection failed after %s attempts",
                    max_attempts
                )

                raise UpstreamServiceUnavailable(
                    "Ollama is unavailable"
                ) from error

            delay = min(
                max_delay,
                base_delay * (2 ** (attempt - 1))
            )

            delay += random.uniform(0, 0.2)

            logger.warning(
                "Connection failed | Attempt %s/%s | retrying in %.2fs",
                attempt,
                max_attempts,
                delay
            )

            await asyncio.sleep(delay)

    raise UpstreamServiceUnavailable(
        "Upstream service is unavailable"
    )
