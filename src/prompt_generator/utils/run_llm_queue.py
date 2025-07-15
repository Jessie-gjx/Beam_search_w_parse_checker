import asyncio
from typing import Any, Awaitable, Callable, Iterable, Dict, List, Tuple
from tqdm import tqdm


class RateLimitExceededError(Exception):
    """Raised by task_func to signal a global rate-limit pause."""

    pass


async def run_llm_queue(
    task_func: Callable[[Any], Awaitable[Any]],
    items: Iterable[Any],
    *,
    concurrency: int = 100,
    max_retries: int = 3,
    rate_limit_pause: float = 60.0,
) -> Tuple[List[Any], Dict[Any, List[str]]]:
    """
    Process `items` with up to `concurrency` parallel workers, retrying
    failures up to `max_retries`. On RateLimitExceededError, pauses
    all workers for `rate_limit_pause` seconds before resuming.

    Returns:
        results: list of successful return values from task_func
        errors: dict mapping each item to its list of exception messages
    """
    items = list(items)
    total_items = len(items)
    queue: asyncio.Queue = asyncio.Queue()
    results: List[Any] = []
    errors: Dict[Any, List[str]] = {}
    pause_event = asyncio.Event()
    pause_event.set()  # start unpaused

    async def resume_after_delay():
        await asyncio.sleep(rate_limit_pause)
        pause_event.set()
        print(f"🔔 Resuming queue after {rate_limit_pause:.0f}s pause.")

    async def worker(name: str):
        while True:
            await pause_event.wait()
            try:
                item, retries = await queue.get()
            except asyncio.CancelledError:
                break

            try:
                # run the user's task and capture its result
                result = await task_func(item)
                results.append(result)
                pbar.update(1)

            except RateLimitExceededError as e:
                errors.setdefault(item, []).append(str(e))
                print(
                    f"[{name}] RATE_LIMIT on {item} (attempt {retries+1}/{max_retries+1}): {e}"
                )

                # trigger a one-time global pause
                if pause_event.is_set():
                    pause_event.clear()
                    print(f"[{name}] Pausing all workers for {rate_limit_pause:.0f}s…")
                    asyncio.create_task(resume_after_delay())

                # retry or finally give up
                if retries < max_retries:
                    queue.put_nowait((item, retries + 1))
                else:
                    print(
                        f"[{name}] BIG FAT ERROR: {item} failed after {retries+1} attempts."
                    )
                    pbar.update(1)

            except Exception as e:
                errors.setdefault(item, []).append(str(e))
                # print(f"[{name}] Error on {item} (attempt {retries+1}/{max_retries+1}): {e}")

                if retries < max_retries:
                    queue.put_nowait((item, retries + 1))
                else:
                    # print(f"[{name}] BIG FAT ERROR: {item} failed after {retries+1} attempts.")
                    pbar.update(1)

            finally:
                queue.task_done()

    # seed the queue
    for itm in items:
        queue.put_nowait((itm, 0))

    # run workers
    with tqdm(total=total_items) as pbar:
        workers = [
            asyncio.create_task(worker(f"worker-{i}")) for i in range(concurrency)
        ]
        await queue.join()
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    return results, errors
