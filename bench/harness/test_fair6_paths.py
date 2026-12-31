"""s721 regression: archive/engine-v19 (fair6 B arm) build paths resolve.

The s667 archive move broke transform.py/build.sh relative paths
(ROOT pointed at archive/), so B could only build from a /tmp copy
and its binary sha never matched the fair6 pin. Assert every path
the transform chain references exists in-tree.
"""
import importlib.util
import os
import unittest

REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_transform():
    path = os.path.join(REPO, "archive", "engine-v19", "transform.py")
    spec = importlib.util.spec_from_file_location("engine_v19_transform", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Fair6BPathsTest(unittest.TestCase):
    def test_transform_inputs_exist(self):
        mod = load_transform()
        self.assertTrue(os.path.isfile(mod.V17), mod.V17)
        # Phase 5 (s737): lineage stage dirs moved to llm.rattle-results
        # at identical paths; engine-v19/engine.rt (fair6 B source) is
        # committed here, regen resurrects stages per archive/INDEX.md.
        with open(os.path.join(REPO, "archive", "INDEX.md")) as f:
            index = f.read()
        for stage in mod.STAGES:
            p = os.path.join(mod.ROOT, stage, "transform.py")
            if not os.path.isfile(p):
                self.assertIn(f"| {stage} | move |", index, p)

    def test_build_sh_v17_path_exists(self):
        p = os.path.join(REPO, "archive", "engine-v19", "..", "..",
                         "engine-v17", "engine.rt")
        self.assertTrue(os.path.isfile(os.path.normpath(p)), p)
        with open(os.path.join(REPO, "archive", "engine-v19",
                               "build.sh")) as f:
            self.assertIn("$HERE/../../engine-v17/engine.rt", f.read())


if __name__ == "__main__":
    unittest.main()
