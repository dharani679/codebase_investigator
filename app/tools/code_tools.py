
from pathlib import Path
import re
import logging
import time
from app.agents.execution_types import SearchCodeMatch


logger = logging.getLogger(__name__)


def search_code(
    repo_path: str,
    keyword: str,
    timeout_seconds: int = 15
) -> list[SearchCodeMatch]:
    repository = Path(repo_path)
    results: list[SearchCodeMatch] = []
    started_at = time.perf_counter()

    for file_path in repository.rglob("*.py"):

        if time.perf_counter() - started_at > timeout_seconds:
            logger.warning(
                "code_search_timed_out timeout_seconds=%d",
                timeout_seconds
            )
            raise TimeoutError("Code search timed out.")

        if ".git" in file_path.parts:
            continue

        try:
            content = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            for line_number, line in enumerate(
                content.splitlines(),
                start=1
            ):
                if time.perf_counter() - started_at > timeout_seconds:
                    logger.warning(
                        "code_search_timed_out timeout_seconds=%d",
                        timeout_seconds
                    )
                    raise TimeoutError("Code search timed out.")

                if re.search(re.escape(keyword), line, re.IGNORECASE):
                    results.append({
                        "file": str(file_path.relative_to(repository)),
                        "line_number": line_number,
                        "code": line.strip()
                    })

        except OSError:
            continue

    logger.info(
        "code_search_finished matches=%d duration_ms=%.1f",
        len(results),
        (time.perf_counter() - started_at) * 1000
    )

    return results


def read_file(
    repo_path: str,
    file_path: str,
    timeout_seconds: int = 15
) -> str:
    started_at = time.perf_counter()

    repository = Path(repo_path).resolve()
    target_file = (repository / file_path).resolve()

    # Prevent reading files outside the repository
    if not target_file.is_relative_to(repository):
        raise ValueError("Invalid file path")

    if not target_file.is_file():
        raise FileNotFoundError("File not found")

    content = target_file.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    if time.perf_counter() - started_at > timeout_seconds:
        raise TimeoutError("File reading timed out.")

    numbered_lines = []

    for line_number, line in enumerate(
        content.splitlines(),
        start=1
    ):
        if time.perf_counter() - started_at > timeout_seconds:
            raise TimeoutError("File reading timed out.")

        numbered_lines.append(f"{line_number}: {line}")

    logger.info(
        "repository_file_read file=%s line_count=%d duration_ms=%.1f",
        file_path,
        len(numbered_lines),
        (time.perf_counter() - started_at) * 1000
    )

    return "\n".join(numbered_lines)
