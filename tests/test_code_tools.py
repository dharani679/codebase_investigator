import tempfile
import unittest
from pathlib import Path

from app.tools.code_tools import read_file, search_code


class CodeToolOutputLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.repository = Path(self.temp_directory.name)

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_read_file_below_limits_preserves_line_numbers(self) -> None:
        (self.repository / "small.py").write_text("first\nsecond", encoding="utf-8")

        result = read_file(str(self.repository), "small.py")

        self.assertEqual(result, "1: first\n2: second")
        self.assertNotIn("TRUNCATED", result)

    def test_read_file_line_limit_includes_notice_and_omitted_line_count(self) -> None:
        (self.repository / "many.py").write_text(
            "\n".join(f"line {index}" for index in range(1, 502)),
            encoding="utf-8",
        )

        result = read_file(str(self.repository), "many.py")
        numbered_lines = [
            line
            for line in result.splitlines()
            if line.partition(":")[0].isdigit()
        ]

        self.assertEqual(len(numbered_lines), 500)
        self.assertTrue(numbered_lines[-1].startswith("500: "))
        self.assertIn("TRUNCATED", result)
        self.assertIn("omitted 1 lines", result)

    def test_read_file_character_limit_applies_before_line_limit(self) -> None:
        (self.repository / "wide.py").write_text(
            "\n".join("x" * 100 for _ in range(400)),
            encoding="utf-8",
        )

        result = read_file(str(self.repository), "wide.py")

        self.assertLessEqual(len(result), 30_000)
        self.assertIn("TRUNCATED", result)
        self.assertIn("omitted", result)
        self.assertLess(len(result.splitlines()), 500)

    def test_search_results_below_limit_have_no_truncation_notice(self) -> None:
        (self.repository / "matches.py").write_text(
            "needle one\nneedle two\n", encoding="utf-8"
        )

        results = search_code(str(self.repository), "needle")

        self.assertEqual(len(results), 2)
        self.assertTrue(all("file" in result for result in results))

    def test_search_caps_matches_and_reports_truncation(self) -> None:
        (self.repository / "matches.py").write_text(
            "\n".join(f"needle {index}" for index in range(101)),
            encoding="utf-8",
        )

        results = search_code(str(self.repository), "needle")

        matches = [result for result in results if "file" in result]
        notices = [result for result in results if "notice" in result]
        self.assertEqual(len(matches), 100)
        self.assertEqual(matches[0]["file"], "matches.py")
        self.assertEqual(matches[0]["line_number"], 1)
        self.assertEqual(len(notices), 1)
        self.assertIn("TRUNCATED", notices[0]["notice"])

    def test_search_caps_long_matching_snippet(self) -> None:
        (self.repository / "long.py").write_text(
            "needle" + "x" * 600, encoding="utf-8"
        )

        result = search_code(str(self.repository), "needle")[0]

        self.assertEqual(len(result["code"]), 500)
        self.assertIn("snippet truncated", result["code"])


if __name__ == "__main__":
    unittest.main()
