import json
from pathlib import Path
import tempfile
import unittest

from common.paths import ROOT, digest
from training.resume_state import CHECKPOINT_FILES, resume_inputs, validate_checkpoint


class ResumeValidationTests(unittest.TestCase):
    def test_missing_optimizer_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            checkpoint = Path(folder)/"checkpoint-50"
            checkpoint.mkdir()
            for name in CHECKPOINT_FILES:
                (checkpoint/name).write_text("fixture", encoding="utf-8")
            (checkpoint/"trainer_state.json").write_text(json.dumps(dict(global_step=50,max_steps=500)))
            self.assertEqual(validate_checkpoint(checkpoint,500)["global_step"],50)
            (checkpoint/"optimizer.pt").unlink()
            with self.assertRaisesRegex(ValueError,"optimizer.pt"):
                validate_checkpoint(checkpoint,500)

    def test_resume_requires_unchanged_saved_state_and_complete_baseline(self):
        raw = ROOT/"reports/raw"
        raw.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=raw) as folder:
            root=Path(folder)
            relative=lambda path:path.relative_to(ROOT).as_posix()
            output=root/"training"
            checkpoint=output/"checkpoint-50"
            checkpoint.mkdir(parents=True)
            for name in CHECKPOINT_FILES:
                (checkpoint/name).write_text("fixture",encoding="utf-8")
            (checkpoint/"trainer_state.json").write_text(json.dumps(dict(global_step=50,max_steps=500)))
            config=dict(output=relative(output),max_steps=500,expected_manifest_sha256="fixed")
            config_path=root/"config.json"
            config_path.write_text(json.dumps(config))
            status=dict(stage="paused",config_sha256=digest(config_path),resume_checkpoint=relative(checkpoint),baseline_directory=relative(root))
            (root/"status.json").write_text(json.dumps(status))
            pause=dict(checkpoint=relative(checkpoint),config_sha256=digest(config_path),checkpoint_files=[dict(name=name,bytes=(checkpoint/name).stat().st_size,sha256=digest(checkpoint/name)) for name in CHECKPOINT_FILES])
            (output/"pause.json").write_text(json.dumps(pause))
            baseline=dict(status="complete",failures=[],successful=660,selected=660)
            (root/"summary.json").write_text(json.dumps(baseline))
            (root/"run.json").write_text(json.dumps(dict(config=config,manifest_sha256="fixed")))
            self.assertEqual(resume_inputs(root,config_path,config)[1]["successful"],660)
            (checkpoint/"tokenizer.json").write_text("unexpected",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"cover all resume state"):
                resume_inputs(root,config_path,config)
            (checkpoint/"tokenizer.json").unlink()
            (checkpoint/"optimizer.pt").write_text("tampered",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"checkpoint changed"):
                resume_inputs(root,config_path,config)
            (root/"status.json").write_text(json.dumps({**status,"stage":"clean_fine_tuning"}))
            with self.assertRaisesRegex(ValueError,"paused worker"):
                resume_inputs(root,config_path,config)


if __name__ == "__main__":
    unittest.main()
