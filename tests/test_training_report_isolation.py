import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common.paths import ROOT
from training import run_fleurs_clean as worker


class ReportIsolationTests(unittest.TestCase):
    def test_full_worker_routes_new_results_without_overwriting_legacy_reports(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            root=Path(folder)
            reports=root/"reports"
            reports.mkdir()
            names=("FLEURS_BASELINE_DEV.json","FLEURS_CLEAN_RUN.md","FLEURS_CLEAN_DEV_COMPARISON.json")
            for name in names:
                (reports/name).write_text("preserve prior result",encoding="utf-8")
            (root/"config.json").write_text(json.dumps(dict(report_directory="reports/new-run",output="checkpoints/new-run")))
            calls=[]
            def fake_run(command,**kwargs):
                calls.append(command)
                if command[3]=="evaluation.asr.evaluate_whisper_transformers":
                    output=root/command[command.index("--output")+1]
                    output.mkdir(parents=True)
                    groups={group:{"normalized":{"wer":{"rate":.2},"cer":{"rate":.1}}} for group in ("overall","language_group:ur","language_group:en")}
                    (output/"summary.json").write_text(json.dumps(dict(groups=groups,status="complete")))
            with patch.object(worker,"ROOT",root), patch.object(worker,"project_path",lambda value:(root/value).resolve()), patch.object(worker.subprocess,"run",side_effect=fake_run), patch("sys.argv",["worker","--config","config.json","--run-id","new-run"]):
                worker.main()
            for name in names:
                self.assertEqual((reports/name).read_text(),"preserve prior result")
                self.assertTrue((reports/"new-run"/name).is_file())
            status=json.loads((root/"runs/new-run/status.json").read_text())
            self.assertEqual(status["stage"],"complete")
            self.assertEqual(status["report_directory"],"reports/new-run")
            self.assertEqual(len(calls),3)

    def test_existing_custom_report_directory_is_rejected_before_creating_job(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            root=Path(folder)
            (root/"reports/existing").mkdir(parents=True)
            (root/"config.json").write_text(json.dumps(dict(report_directory="reports/existing")))
            with patch.object(worker,"ROOT",root), patch.object(worker,"project_path",lambda value:(root/value).resolve()), patch("sys.argv",["worker","--config","config.json","--run-id","new-run"]):
                with self.assertRaisesRegex(FileExistsError,"already exists"):
                    worker.main()
            self.assertFalse((root/"runs/new-run").exists())


if __name__ == "__main__":
    unittest.main()
