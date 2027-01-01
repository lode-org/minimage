#!/usr/bin/env python3
"""Drift that the sync patterns leave alone still fails the parser check.

Each case edits a copy of the tracked files the check reads. When cogapp is
importable, each case also runs scripts/sync-version.py on that copy and
asserts that the edit survives, so `git diff --exit-code` alone would pass it.
"""

import contextlib
import importlib.util
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_site_indexes as indexes
import check_version_lockstep as lockstep
import crate_version

try:
    import cogapp  # noqa: F401
except ImportError:
    sync = None
else:
    spec = importlib.util.spec_from_file_location(
        "sync_version", lockstep.ROOT / "scripts" / "sync-version.py"
    )
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)


class Drift(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        sources = {rel for rel, _ in lockstep.sources(lockstep.ROOT)}
        sources.update(
            path.relative_to(lockstep.ROOT)
            for path in indexes.source_paths(lockstep.ROOT)
        )
        for rel in sources:
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lockstep.ROOT / rel, self.root / rel)
        self.v, self.tag = lockstep.sources_of_truth(self.root)

    def text(self, rel):
        return (self.root / rel).read_text(encoding="utf-8")

    def edit(self, rel, old, new):
        text = self.text(rel)
        self.assertIn(old, text)
        (self.root / rel).write_text(text.replace(old, new, 1), encoding="utf-8")

    def run_sync(self, *argv):
        sync.ROOT = self.root
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(sync.main(argv), 0)

    def assertFails(self, rel):
        if sync is not None:
            before = self.text(rel)
            self.run_sync()
            self.assertEqual(self.text(rel), before, "the sync rewrote the edit")
        errors = lockstep.check(self.root)
        self.assertTrue(any(e.startswith(f"{rel}: ") for e in errors), errors)

    def test_clean_copy_passes(self):
        self.assertEqual(lockstep.check(self.root), [])

    def test_reformatted_readme_revision(self):
        line = f"revision = {self.tag}\n"
        self.edit("README.md", line, "  revision=v0.1.3\n")
        self.assertFails("README.md")

    def test_reformatted_readme_find_package(self):
        minor = ".".join(self.tag.removeprefix("v").split(".")[:2])
        old = f"find_package(minimage {minor} REQUIRED)"
        self.edit("README.md", old, "find_package( minimage 0.1 REQUIRED)")
        self.assertFails("README.md")

    def test_reformatted_cmake_consumer_find_package(self):
        minor = ".".join(self.v.split(".")[:2])
        old = f"find_package(minimage {minor} REQUIRED CONFIG)"
        self.edit(lockstep.CONSUMER, old, "find_package( minimage 0.1 REQUIRED CONFIG)")
        self.assertFails(lockstep.CONSUMER)

    @unittest.skipIf(sync is None, "needs cogapp")
    def test_development_bump_moves_the_cmake_consumer(self):
        crate_version.set_crate_version("10.20.30", self.root / "Cargo.toml")
        errors = lockstep.check(self.root)
        self.assertTrue(any(e.startswith(f"{lockstep.CONSUMER}: ") for e in errors), errors)
        self.run_sync()
        self.assertIn("find_package(minimage 10.20 REQUIRED CONFIG)", self.text(lockstep.CONSUMER))
        self.assertEqual(lockstep.check(self.root), [])

    def test_reformatted_cargo_lock(self):
        entry = f'name = "minimage"\nversion = "{self.v}"'
        self.edit("Cargo.lock", entry, "name = 'minimage'\nversion = '9.9.9'")
        self.assertFails("Cargo.lock")

    def test_second_version_key_in_burn_crate(self):
        rel = "burn/Cargo.toml"
        self.edit(rel, 'edition = "2021"', 'edition = "2021"\nversion = "8.8.8"')
        self.assertFails(rel)

    def test_second_version_key_in_citation(self):
        self.edit("CITATION.cff", "license: MIT\n", "license: MIT\nversion: 8.8.8\n")
        self.assertFails("CITATION.cff")

    def test_second_version_key_in_codemeta(self):
        old = '  "name": "minimage",\n'
        self.edit("codemeta.json", old, '  "name": "minimage", "version": "8.8.8",\n')
        self.assertFails("codemeta.json")

    def test_reformatted_zenodo_version(self):
        self.edit(".zenodo.json", f'  "version": "{self.v}",', '  "version" : "9.9.9",')
        self.assertFails(".zenodo.json")

    def test_codemeta_date_follows_citation(self):
        released = lockstep.load_cff(self.root, "CITATION.cff")["date-released"]
        old = f'"datePublished": "{released}"'
        self.edit("codemeta.json", old, '"datePublished": "2000-01-01"')
        self.assertFails("codemeta.json")

    def test_off_allowlist_tag_in_wrap(self):
        line = f"revision = {self.tag}\n"
        self.edit(lockstep.WRAP, line, f"revision = {self.tag}-vendor\n")
        self.assertFails(lockstep.WRAP)

    def test_off_allowlist_tag_in_cargo_lock(self):
        entry = f'name = "minimage-python"\nversion = "{self.v}"'
        self.edit("Cargo.lock", entry, f'{entry[:-1]}+local"')
        self.assertFails("Cargo.lock")

    def test_release_tag_needs_the_release_commit(self):
        # A version ahead of the wrap tag, as before `sync-version.py --release`.
        nxt = "10.20.30"
        crate_version.set_crate_version(nxt, self.root / "Cargo.toml")
        errors = lockstep.check(self.root, pushed_tag=f"v{nxt}")
        self.assertIn(f"tag v{nxt}: expected the wrap tag, {self.tag!r}", errors)

    @unittest.skipIf(sync is None, "needs cogapp")
    def test_release_sync_moves_every_snippet(self):
        self.run_sync("--release")
        for rel in sync.WRAPS:
            self.assertIn(f"revision = v{self.v}\n", self.text(rel))
        minor = ".".join(self.v.split(".")[:2])
        for rel in [*lockstep.SNIPPETS, lockstep.CONSUMER]:
            self.assertIn(f"find_package(minimage {minor} REQUIRED", self.text(rel))
        today = sync.datetime.datetime.now(sync.datetime.timezone.utc).date()
        self.assertIn(f'date-released: "{today.isoformat()}"\n', self.text("CITATION.cff"))
        self.assertIn(f'"datePublished": "{today.isoformat()}",\n', self.text("codemeta.json"))
        self.assertEqual(lockstep.check(self.root, pushed_tag=f"v{self.v}"), [])

    @unittest.skipIf(sync is None, "needs cogapp")
    def test_cog_bump_hooks_pass_the_tag_check(self):
        cargo = self.root / "Cargo.toml"
        crate_version.set_crate_version("10.20.30-rc.1", cargo)
        self.assertEqual(crate_version.crate_version(cargo), "10.20.30-rc.1")
        self.run_sync("--release")
        self.assertEqual(lockstep.check(self.root, pushed_tag="v10.20.30-rc.1"), [])

    @unittest.skipIf(sync is None, "needs cogapp")
    def test_every_checked_file_is_synced(self):
        self.assertIs(sync.SNIPPETS, lockstep.SNIPPETS)
        self.assertEqual(sync.CONSUMER, lockstep.CONSUMER)
        static = {
            lockstep.helper,
            lockstep.python_crate,
            lockstep.pyproject,
            lockstep.meson_build,
        }
        before = {rel: self.text(rel) for rel, _ in lockstep.sources(self.root)}
        crate_version.set_crate_version("10.20.30", self.root / "Cargo.toml")
        self.run_sync("--release")
        manual = self.text("website/llms-full.txt")
        self.assertIn("revision = v10.20.30", manual)
        self.assertIn("find_package(minimage 10.20 ", manual)
        self.assertEqual(manual, indexes.render_full(self.root))
        for rel, reader in lockstep.sources(self.root):
            if reader in static:
                continue
            self.assertNotEqual(self.text(rel), before[rel], f"{rel} was not synced")
            if rel == "Cargo.toml":
                continue
            synced = self.text(rel)
            (self.root / rel).write_text(before[rel], encoding="utf-8")
            errors = lockstep.check(self.root, pushed_tag="v10.20.30")
            self.assertTrue(
                any(e.startswith(f"{rel}: ") for e in errors),
                f"{rel} checked without failing when unsynced: {errors}",
            )
            (self.root / rel).write_text(synced, encoding="utf-8")
        self.assertEqual(lockstep.check(self.root, pushed_tag="v10.20.30"), [])


if __name__ == "__main__":
    unittest.main()
