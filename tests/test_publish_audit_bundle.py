"""Unit tests for scripts/publish_audit_bundle.py and keyframes generation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.publish_audit_bundle import (  # noqa: E402
    collect_run_artifacts,
    discover_latest_run_id,
    parse_github_owner_repo,
    publish_orphan_bundle,
)


class TestPublishAuditBundle(unittest.TestCase):
    def test_parse_github_owner_repo(self) -> None:
        self.assertEqual(
            parse_github_owner_repo("https://github.com/genta2223/robo_olympics_110m_hurdles.git"),
            ("genta2223", "robo_olympics_110m_hurdles"),
        )
        self.assertEqual(
            parse_github_owner_repo("git@github.com:genta2223/robo_olympics_110m_hurdles.git"),
            ("genta2223", "robo_olympics_110m_hurdles"),
        )

    def test_collect_and_publish_orphan_bundle_to_bare_remote(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_pub_", ignore_cleanup_errors=True) as tmp:
            bare_remote = os.path.join(tmp, "remote.git")
            work_repo = os.path.join(tmp, "repo")
            runs_dir = os.path.join(tmp, "drive", "runs")
            inbox_dir = os.path.join(tmp, "drive", "audit_inbox")
            run_id = "stage_test_20261220_000001"
            run_subdir = os.path.join(runs_dir, run_id)
            os.makedirs(run_subdir, exist_ok=True)
            os.makedirs(inbox_dir, exist_ok=True)
            os.makedirs(work_repo, exist_ok=True)

            # Initialize bare remote + local repo on main
            subprocess.run(["git", "init", "--bare", bare_remote], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "init", "-b", "main"], cwd=work_repo, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.name", "genta2223"], cwd=work_repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "genta2223@users.noreply.github.com"],
                cwd=work_repo,
                check=True,
            )
            subprocess.run(["git", "remote", "add", "origin", bare_remote], cwd=work_repo, check=True)
            with open(os.path.join(work_repo, "README.md"), "w", encoding="utf-8") as f:
                f.write("# test\n")
            subprocess.run(["git", "add", "README.md"], cwd=work_repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=work_repo, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "push", "-u", "origin", "main"], cwd=work_repo, check=True, stderr=subprocess.DEVNULL)

            # Create fake Drive artifacts
            with open(os.path.join(run_subdir, f"{run_id}_summary.json"), "w", encoding="utf-8") as f:
                json.dump({"run_id": run_id, "metrics": {"goal_success_rate": 0.5}}, f)
            with open(os.path.join(run_subdir, f"{run_id}_learning_curve.png"), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nfake_curve")
            with open(os.path.join(run_subdir, f"{run_id}_keyframes.png"), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nfake_keyframes")
            with open(os.path.join(run_subdir, f"{run_id}_eval.mp4"), "wb") as f:
                f.write(b"fake_mp4_bytes")

            self.assertEqual(discover_latest_run_id(inbox_dir=inbox_dir, runs_dir=runs_dir), run_id)

            artifacts = collect_run_artifacts(
                run_id=run_id, inbox_dir=inbox_dir, runs_dir=runs_dir, repo_dir=work_repo
            )
            self.assertEqual(
                set(artifacts.keys()),
                {"summary.json", "learning_curve.png", "keyframes.png", "eval.mp4"},
            )

            res = publish_orphan_bundle(
                repo_dir=work_repo,
                run_id=run_id,
                artifacts=artifacts,
                branch="audit-latest",
                remote="origin",
                dry_run=False,
            )
            manifest = res["manifest"]
            self.assertEqual(manifest["run_id"], run_id)
            # Ensure no absolute user path leaks in manifest
            manifest_str = json.dumps(manifest)
            self.assertNotIn(tmp, manifest_str)

            # Main working tree must stay completely clean
            status = subprocess.run(
                ["git", "-C", work_repo, "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertEqual(status, "")

            # Verify audit-latest branch exists on remote and contains latest/ files
            ls_tree = subprocess.run(
                ["git", "--git-dir", bare_remote, "ls-tree", "-r", "--name-only", "audit-latest"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
            self.assertEqual(
                set(ls_tree),
                {
                    "latest/eval.mp4",
                    "latest/keyframes.png",
                    "latest/learning_curve.png",
                    "latest/manifest.json",
                    "latest/summary.json",
                },
            )


if __name__ == "__main__":
    unittest.main()
