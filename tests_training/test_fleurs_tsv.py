from pathlib import Path
import tempfile
import unittest

from scripts.data.audit_fleurs import ROOT, read_tsv


class FleursTsvTests(unittest.TestCase):
    def test_literal_quotes_do_not_merge_records_or_shift_fields(self):
        (ROOT/"data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            path = Path(folder)/"test.tsv"
            path.write_text('1\tone.wav\t"Quoted words\tquoted words\tq u o t e d\t16000\tFEMALE\n'
                            '2\ttwo.wav\tAnother line"\tanother line\ta n o t h e r\t32000\tMALE\n', encoding="utf-8")
            rows = list(read_tsv(path))
            self.assertEqual(len(rows), 2)
            self.assertEqual([len(r) for r in rows], [7, 7])
            self.assertEqual([r[5] for r in rows], ["16000", "32000"])


if __name__ == "__main__":
    unittest.main()
