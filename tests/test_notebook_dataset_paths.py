import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def notebook_sources(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        notebook = json.load(file)
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def assignment(source, name):
    lines = source.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{name} ="))
    for end in range(start + 1, len(lines) + 1):
        try:
            tree = ast.parse("".join(lines[start:end]))
        except SyntaxError:
            continue
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assign):
            return compile(tree, "<notebook assignment>", "exec")
    raise ValueError(f"Unable to parse assignment to {name}")


class NotebookDatasetPathTests(unittest.TestCase):
    def test_dataset_paths_are_rooted_at_repository_from_subdirectory(self):
        for notebook, root_name, dataset in (
            ("Amazon.ipynb", "PROJECT_ROOT", "amazon"),
            ("DBLP.ipynb", "PROJECT_ROOT", "dblp"),
            ("Facebook.ipynb", "PROJECT_DIR", "facebook"),
            ("Youtube.ipynb", "PROJECT_DIR", "youtube"),
        ):
            source = next(
                source for source in notebook_sources(notebook)
                if "DATA_DIR =" in source
            )
            root_assignment = assignment(source, root_name)
            data_assignment = assignment(source, "DATA_DIR")
            for cwd in (ROOT, ROOT / "src"):
                with self.subTest(notebook=notebook, cwd=cwd):
                    context = {"Path": Path}
                    with patch.object(Path, "cwd", return_value=cwd):
                        exec(root_assignment, context)
                        exec(data_assignment, context)
                    self.assertEqual(context["DATA_DIR"], ROOT / "data" / dataset)

    def test_facebook_setup_checks_helpers_without_installing(self):
        source = notebook_sources("Facebook.ipynb")[0]
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            src = project / "src"
            src.mkdir()
            (src / "community_detection_utils.py").write_text("utility")
            (src / "isolated_orc_worker.py").write_text("worker")
            with patch.object(Path, "cwd", return_value=src):
                with self.assertRaisesRegex(FileNotFoundError, "isolated_orc_runner.py"):
                    exec(compile(source, "Facebook.ipynb", "exec"), {})
                runner = src / "isolated_orc_runner.py"
                runner.write_text("existing runner")
                with redirect_stdout(StringIO()):
                    exec(compile(source, "Facebook.ipynb", "exec"), {})
                self.assertEqual(runner.read_text(), "existing runner")


if __name__ == "__main__":
    unittest.main()
