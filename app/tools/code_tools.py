
from pathlib import Path
import re
import logging
import time
from app.agents.execution_types import SearchCodeMatch, ToolTruncationNotice


logger = logging.getLogger(__name__)
MAX_SEARCH_MATCHES = 100
MAX_SEARCH_SNIPPET_CHARACTERS = 500
SEARCH_SNIPPET_TRUNCATION_SUFFIX = " [snippet truncated]"
MAX_READ_FILE_LINES = 500
MAX_READ_FILE_CHARACTERS = 30_000


def search_code(
    repo_path: str,
    keyword: str,
    timeout_seconds: int = 15
) -> list[SearchCodeMatch | ToolTruncationNotice]:
    repository = Path(repo_path)
    results: list[SearchCodeMatch | ToolTruncationNotice] = []
    started_at = time.perf_counter()

    truncated = False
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
                    if len(results) >= MAX_SEARCH_MATCHES:
                        truncated = True
                        break
                    snippet = line.strip()
                    if len(snippet) > MAX_SEARCH_SNIPPET_CHARACTERS:
                        snippet = (
                            snippet[:
                                MAX_SEARCH_SNIPPET_CHARACTERS
                                - len(SEARCH_SNIPPET_TRUNCATION_SUFFIX)
                            ]
                            + SEARCH_SNIPPET_TRUNCATION_SUFFIX
                        )
                    results.append({
                        "file": str(file_path.relative_to(repository)),
                        "line_number": line_number,
                        "code": snippet
                    })
            if truncated:
                break

        except OSError:
            continue

    logger.info(
        "code_search_finished matches=%d duration_ms=%.1f",
        len(results),
        (time.perf_counter() - started_at) * 1000
    )

    if truncated:
        results.append(
            {"notice": f"[TRUNCATED: search results limited to {MAX_SEARCH_MATCHES} matches.]"}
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

    source_lines = content.splitlines()
    numbered_lines: list[str] = []
    output_characters = 0

    for line_number, line in enumerate(source_lines, start=1):
        if time.perf_counter() - started_at > timeout_seconds:
            raise TimeoutError("File reading timed out.")

        if line_number > MAX_READ_FILE_LINES:
            break
        numbered_line = f"{line_number}: {line}"
        addition_length = len(numbered_line) + (1 if numbered_lines else 0)
        if output_characters + addition_length > MAX_READ_FILE_CHARACTERS:
            break
        numbered_lines.append(numbered_line)
        output_characters += addition_length

    omitted_line_count = len(source_lines) - len(numbered_lines)
    truncated = omitted_line_count > 0
    if truncated:
        notice = (
            "[TRUNCATED: read_file output limited to 500 lines or 30000 characters; "
            f"omitted {omitted_line_count} lines.]"
        )
        while numbered_lines:
            output = "\n".join(numbered_lines)
            if len(output) + 1 + len(notice) <= MAX_READ_FILE_CHARACTERS:
                break
            numbered_lines.pop()
            omitted_line_count = len(source_lines) - len(numbered_lines)
            notice = (
                "[TRUNCATED: read_file output limited to 500 lines or 30000 characters; "
                f"omitted {omitted_line_count} lines.]"
            )
        result = "\n".join(numbered_lines + [notice])
    else:
        result = "\n".join(numbered_lines)

    logger.info(
        "repository_file_read file=%s line_count=%d duration_ms=%.1f",
        file_path,
        len(numbered_lines),
        (time.perf_counter() - started_at) * 1000
    )

    return result
