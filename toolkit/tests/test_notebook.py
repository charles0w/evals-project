"""
Offline tests for notebooks/eval_pipeline_demo.ipynb and the packaging claims.

The notebook's code uses only the standard library, so it is replayed here without Jupyter
and compared with its saved outputs. If the comparison fails after a deliberate change to
the toolkit, harness or recorded scores, the saved outputs are stale. Refresh them with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/eval_pipeline_demo.ipynb

Run from the repo root:
    python -m unittest discover -s toolkit/tests -v
"""
import ast
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "toolkit"))
import ceo_report  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "eval_pipeline_demo.ipynb"
SLOW = "range(300)"   # the 300-world cell takes 10 seconds or more, so it is not replayed


def code_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return [("".join(c["source"]), "".join("".join(o["text"]) for o in c["outputs"]))
            for c in cells if c["cell_type"] == "code"]


class NotebookTests(unittest.TestCase):
    def setUp(self):
        # The setup cell edits sys.path, moves the reliability store and makes a temp folder.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        for patcher in (mock.patch.object(sys, "path", list(sys.path)),
                        mock.patch.object(tempfile, "tempdir", folder.name),
                        mock.patch.object(ceo_report, "_REL_STORE", ceo_report._REL_STORE),
                        mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used"))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.outside = folder.name

    def test_saved_outputs_match_the_code(self):
        os.chdir(NOTEBOOK.parent)
        scope, cells = {}, code_cells()
        replayed = [cell for cell in cells if SLOW not in cell[0]]
        self.assertEqual(len(cells) - len(replayed), 1)
        for source, saved in replayed:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(source, scope)
            self.assertEqual(out.getvalue(), saved, "saved outputs are stale, see the top of this file")

    def test_running_outside_the_repo_says_so(self):
        os.chdir(self.outside)
        with self.assertRaisesRegex(FileNotFoundError, "clone of evals-project"):
            exec(code_cells()[0][0], {})

    def test_self_preference_test_is_not_sold_as_proof_of_favoritism(self):
        """Judges that only spread their scores differently trip it, so the notebook must show that."""
        saved = "".join(out for _, out in code_cells())
        row = re.search(r"^0\.00 +1\.5 / 0\.5 +(\d+)% +(\d+)%$", saved, re.M)
        self.assertIsNotNone(row)
        self.assertGreater(int(row.group(2)), 50)


@unittest.skipUnless(hasattr(sys, "stdlib_module_names"), "needs Python 3.10+")
class ResearchExtraTests(unittest.TestCase):
    def test_extra_covers_every_import_in_research(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        extra = re.findall(r'"([\w-]+)"', re.search(r"^research = \[(.*?)\]", text, re.M | re.S).group(1))
        files = list((ROOT / "research").rglob("*.py"))
        known = {f.stem for f in files} | set(sys.stdlib_module_names)
        known |= {"sklearn" if name == "scikit-learn" else name for name in extra}
        missing = set()
        for f in files:
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                         else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                missing |= {(f.name, name.split(".")[0]) for name in names} - {(f.name, k) for k in known}
        self.assertEqual(missing, set(), "imported in research/ but not in the research extra")


if __name__ == "__main__":
    unittest.main()
