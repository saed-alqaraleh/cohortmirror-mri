"""Static release checks for notebook purity and the archived study configuration."""

import ast
import csv
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
ARCHITECTURES = {"VGG19", "ResNet50V2", "Swin-Tiny", "ConvNeXt-Tiny"}


def load_notebook(path):
    return json.loads(path.read_text(encoding="utf-8"))


def literal_config(notebook):
    body = ast.parse("".join(notebook["cells"][3]["source"])).body
    values = {}
    for node in body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return values


class TrainingSourceTests(unittest.TestCase):
    def test_notebook_hygiene_and_syntax(self):
        notebooks = sorted(TRAINING.rglob("*.ipynb"))
        self.assertEqual(len(notebooks), 12)
        for path in notebooks:
            with self.subTest(notebook=path.name):
                nb = load_notebook(path)
                self.assertEqual(set(nb["metadata"]), {"kernelspec", "language_info"})
                for idx, cell in enumerate(nb["cells"]):
                    self.assertEqual(cell["metadata"], {})
                    self.assertNotIn("attachments", cell)
                    source = "".join(cell["source"])
                    self.assertIsNone(re.search(r"(?i)sub[-_](?:patient|control)\d+", source))
                    self.assertNotIn("/content/drive/MyDrive", source)
                    if cell["cell_type"] == "code":
                        self.assertIsNone(cell["execution_count"])
                        self.assertEqual(cell["outputs"], [])
                        compile(source, f"{path.name}:cell{idx}", "exec")
        for path in (TRAINING / "preprocessing").glob("*.py"):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_archived_training_configuration(self):
        with (ROOT / "Data/S6_all_80_training_configuration_digest.csv").open(newline="") as handle:
            records = list(csv.DictReader(handle))
        self.assertEqual(len(records), 80)
        self.assertEqual({r["model"] for r in records}, ARCHITECTURES)
        for experiment, folder in (("A", "neurocon"), ("B", "tao_wu")):
            for fold in range(1, 6):
                nb = load_notebook(TRAINING / folder / f"fold_{fold:02d}.ipynb")
                c = literal_config(nb)
                self.assertEqual(c["TARGET_OUTER_FOLD"], fold - 1)
                self.assertFalse(c["RUN_TRAINING"])
                self.assertEqual(c["N_OUTER_FOLDS"], 5)
                self.assertEqual(c["INNER_VALIDATION_FRACTION"], 0.20)
                self.assertEqual(c["QC_POLICY"], "exclude_exact_black")
                self.assertEqual(c["IMAGE_SIZE"], (224, 224))
                rows = [r for r in records if r["experiment"] == experiment and int(r["fold"]) == fold]
                self.assertEqual({(r["model"], int(r["overlap"])) for r in rows},
                                 {(a, o) for a in ARCHITECTURES for o in (0, 100)})
                for r in rows:
                    self.assertEqual(c["MANUSCRIPT_FIXED_SEEDS"][fold - 1], int(r["seed"]))
                    for key, col in (
                        ("HEAD_EPOCHS", "head_epochs"), ("FINETUNE_EPOCHS", "finetune_epochs"),
                        ("PATIENCE", "patience"), ("HEAD_LR", "head_lr"), ("FINETUNE_LR", "finetune_lr"),
                        ("MAX_LEAK_FRACTION_PER_SUBJECT", "donor_fraction"),
                        ("MAX_LEAK_SLICES_PER_SUBJECT", "donor_cap"),
                    ):
                        self.assertEqual(c[key], float(r[col]))
                for flag in ("RUN_VGG19", "RUN_RESNET50V2", "RUN_SWIN", "RUN_CONVNEXT"):
                    self.assertTrue(c[flag])

    def test_frozen_external_protocol(self):
        for path in (TRAINING / "external").glob("*.ipynb"):
            nb = load_notebook(path)
            c = literal_config(nb)
            self.assertFalse(c["RUN_EXTERNAL_INFERENCE"])
            self.assertEqual(set(c["ARCHITECTURES"]), ARCHITECTURES)
            self.assertEqual(c["OVERLAPS"], (0, 100))
            self.assertEqual(c["SOURCE_FOLD_SEEDS"], {1: 42, 2: 101, 3: 202, 4: 303, 5: 404})
            source = "\n".join("".join(x["source"]) for x in nb["cells"] if x["cell_type"] == "code")
            self.assertIn("source_threshold", source)
            self.assertIn("source_checkpoint_sha256", source)
            self.assertNotRegex(source, r"\.fit\s*\(")
            self.assertNotRegex(source, r"\.backward\s*\(")


if __name__ == "__main__":
    unittest.main()
