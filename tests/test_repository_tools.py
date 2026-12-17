import tempfile
import unittest
from pathlib import Path

from app.tools.repository_tools import get_file_structure


class RepositoryToolOutputLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.repository = Path(self.temp_directory.name)

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_file_structure_below_limit_has_no_notice(self) -> None:
        for name in ("one.py", "two.py"):
            (self.repository / name).touch()

        result = get_file_structure(str(self.repository))

        self.assertEqual(set(result), {"one.py", "two.py"})

    def test_file_structure_caps_paths_and_reports_truncation(self) -> None:
        for index in range(501):
            (self.repository / f"file_{index:03}.py").touch()

        result = get_file_structure(str(self.repository))

        paths = [path for path in result if not path.startswith("[TRUNCATED:")]
        notices = [path for path in result if path.startswith("[TRUNCATED:")]
        self.assertEqual(len(paths), 500)
        self.assertEqual(len(notices), 1)
        self.assertIn("500 paths", notices[0])


if __name__ == "__main__":
    unittest.main()
