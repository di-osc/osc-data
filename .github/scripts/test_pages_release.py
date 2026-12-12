import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pages_release import latest_release_tag


class PagesReleaseTest(unittest.TestCase):
    def test_selects_highest_numeric_version_independent_of_order(self):
        self.assertEqual(
            latest_release_tag(
                "123\trefs/tags/v0.10.0\n456\trefs/tags/v0.9.9\n789\trefs/tags/v0.10.0^{}\n"
                "abc\trefs/tags/v9.0.0-rc.1\ndef\trefs/tags/v9.0.0.post1\n"
                "fed\trefs/tags/v09.0.0\n012\trefs/heads/main\n"
            ),
            "v0.10.0",
        )

    def test_no_stable_tag_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "No stable release tags"):
            latest_release_tag("123\trefs/tags/v0.5.0-rc.1\n")

    def test_cli_emits_deployment_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                 "commit", "--quiet", "--allow-empty", "--no-gpg-sign", "-m", "Test"],
                check=True,
            )
            for tag in ("v0.4.0", "v0.4.1"):
                subprocess.run(["git", "-C", str(repo), "tag", "--no-sign", tag], check=True)

            output = repo / "output"
            script = str(Path(__file__).with_name("pages_release.py"))
            for tag, expected in (("v0.4.0", "false"), ("v0.4.1", "true")):
                with self.subTest(tag=tag):
                    output.write_text("", encoding="utf-8")
                    subprocess.run(
                        [sys.executable, script, tag, str(repo), str(output)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(output.read_text(encoding="utf-8"), f"eligible={expected}\n")
