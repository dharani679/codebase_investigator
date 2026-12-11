import subprocess
import logging
import time
from pathlib import Path
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parents[2]
REPOSITORY_DIR = BASE_DIR / "repositories"
logger = logging.getLogger(__name__)


def clone_repository(github_url: str) -> str:
    parsed_url = urlparse(github_url)
    parts = [part for part in parsed_url.path.strip("/").split("/") if part]
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname != "github.com"
        or parsed_url.username
        or parsed_url.password
        or len(parts) != 2
        or any(part in {".", ".."} for part in parts)
    ):
        raise ValueError("Expected an HTTPS GitHub repository URL (owner/repository).")

    REPOSITORY_DIR.mkdir(parents=True, exist_ok=True)
    owner, repo_name = parts
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    if not owner or not repo_name:
        raise ValueError("GitHub owner and repository name must not be empty.")
    repo_path = REPOSITORY_DIR / owner / repo_name
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    if repo_path.exists():
        logger.info("repository_reused repository=%s/%s", owner, repo_name)
        return str(repo_path)
    started_at = time.perf_counter()
    logger.info("repository_clone_started repository=%s/%s", owner, repo_name)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", github_url, str(repo_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120
        )
        logger.info(
            "repository_clone_finished repository=%s/%s duration_ms=%.1f",
            owner,
            repo_name,
            (time.perf_counter() - started_at) * 1000,
        )
        return str(repo_path)
    except subprocess.CalledProcessError as error:
        logger.exception("repository_clone_failed repository=%s/%s", owner, repo_name)
        raise RuntimeError(
            f"Repository cloning failed: {error.stderr}"
        )
    except subprocess.TimeoutExpired:
        logger.exception("repository_clone_timed_out repository=%s/%s", owner, repo_name)
        raise RuntimeError("Repository cloning timed out.")
 

def get_file_structure(
    repo_path: str,
    timeout_seconds: int = 15
) -> list[str]:
    repository = Path(repo_path)

    if not repository.exists():
        raise FileNotFoundError("Repository not found")

    started_at = time.perf_counter()
    files = []

    for item in repository.rglob("*"):

        # Check whether the execution time has exceeded the limit.
        elapsed_time = time.perf_counter() - started_at

        if elapsed_time > timeout_seconds:
            logger.warning(
                "repository_file_structure_timeout timeout_seconds=%d",
                timeout_seconds,
            )
            raise TimeoutError(
                "File structure extraction timed out."
            )

        if ".git" in item.parts:
            continue

        if item.is_file():
            files.append(str(item.relative_to(repository)))

    logger.info(
        "repository_file_structure_read file_count=%d duration_ms=%.1f",
        len(files),
        (time.perf_counter() - started_at) * 1000,
    )

    return files
    repository = Path(repo_path)
    if not repository.exists():
        raise FileNotFoundError("Repository not found")
    files = []
    for item in repository.rglob("*"):
        if ".git" in item.parts:
            continue
        if item.is_file():
            files.append(str(item.relative_to(repository)))
    logger.info("repository_file_structure_read file_count=%d", len(files))
    return files
