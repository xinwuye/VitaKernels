"""Include only public workload assets, never host-generated case packs."""

from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            return
        # Use the same allowlist as the source distribution.
        root = Path(self.build_lib) / "vitakernels" / "_assets"
        for name in self.get_finalized_command("egg_info").filelist.files:
            path = Path(name)
            if path.parts[0] not in {
                "scripts", "protocols", "tasks", "third_party", "docs", "requirements",
                "LICENSES", "README.md", "THIRD_PARTY.md", "LICENSE",
            }:
                continue
            if path.is_symlink() or path.name in {"final_evaluation.yaml", "manifest.yaml"}:
                raise ValueError(f"Unexpected asset: {path}")
            self.mkpath(str((root / path).parent))
            self.copy_file(name, str(root / path))


setup(cmdclass={"build_py": BuildPy})
