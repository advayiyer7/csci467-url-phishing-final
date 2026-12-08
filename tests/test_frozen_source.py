"""The readability cleanup must not let changed experiment logic pass the audit."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_results import verify_frozen_files


class FrozenSourceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.original = b"x=1\n"
        self.hashes = {"model.py": hashlib.sha256(self.original).hexdigest()}
        archive = self.root / "provenance/evaluated_source"
        archive.mkdir(parents=True)
        (archive / "model.py").write_bytes(self.original)

    def test_comments_and_spacing_are_allowed(self):
        (self.root / "model.py").write_text("# Explain the constant.\nx = 1\n")
        self.assertEqual(verify_frozen_files(self.root, self.hashes), ["model.py"])

    def test_changed_calculation_is_rejected(self):
        (self.root / "model.py").write_text("x = 2\n")
        with self.assertRaisesRegex(ValueError, "Source logic changed"):
            verify_frozen_files(self.root, self.hashes)

    def test_modified_archive_is_rejected(self):
        (self.root / "model.py").write_text("x = 1\n")
        (self.root / "provenance/evaluated_source/model.py").write_text("x = 1\n")
        with self.assertRaisesRegex(ValueError, "Archived source hash mismatch"):
            verify_frozen_files(self.root, self.hashes)

    def test_data_must_match_exactly(self):
        (self.root / "scores.csv").write_text("score\n0.9\n")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            verify_frozen_files(
                self.root, {"scores.csv": hashlib.sha256(b"old").hexdigest()}
            )


if __name__ == "__main__":
    unittest.main()
