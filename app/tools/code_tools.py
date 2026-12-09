from pathlib import Path
import re
import logging


logger = logging.getLogger(__name__)

def search_code(repo_path: str, keyword: str) -> list:
    repository = Path(repo_path)
    results = []
    for file_path in repository.rglob("*.py"):
        if ".git" in file_path.parts:
            continue
        try:
            content = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )
            for line_number, line in enumerate(content.splitlines(), start=1):
                if re.search(re.escape(keyword), line, re.IGNORECASE):
                    results.append({
                        "file": str(file_path.relative_to(repository)),
                        "line_number": line_number,
                        "code": line.strip()
                    })
        except OSError:
            continue
    logger.info("code_search_finished matches=%d", len(results))
    return results


def read_file(repo_path: str, file_path: str) -> str:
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
    numbered_lines = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        numbered_lines.append(f"{line_number}: {line}")
    logger.info("repository_file_read file=%s line_count=%d", file_path, len(numbered_lines))
    return "\n".join(numbered_lines)
