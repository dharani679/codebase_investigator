from app.tools.repository_tools import clone_repository
from app.tools.code_tools import read_file

repo_path = clone_repository(
    "https://github.com/tiangolo/fastapi"
)

content = read_file(
    repo_path,
    "fastapi/applications.py"
)

print(content[:2000])
