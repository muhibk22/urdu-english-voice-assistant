import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts.data import download_fleurs


class FleursDownloadTests(unittest.TestCase):
    def setUp(self):
        (download_fleurs.ROOT/"data").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=download_fleurs.ROOT/"data")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_integrity_rejects_wrong_size_and_hash(self):
        path = self.root/"file"
        path.write_bytes(b"audio")
        item = dict(size=5, lfs=dict(sha256=hashlib.sha256(b"audio").hexdigest()))
        self.assertTrue(download_fleurs.valid(path, item))
        item["size"] = 6
        self.assertFalse(download_fleurs.valid(path, item))
        item["size"] = 5
        item["lfs"]["sha256"] = "0"*64
        self.assertFalse(download_fleurs.valid(path, item))

    def test_git_blob_integrity_uses_header(self):
        path = self.root/"text"
        path.write_bytes(b"text")
        item = dict(size=4, blobId=hashlib.sha1(b"blob 4\0text").hexdigest())
        self.assertTrue(download_fleurs.valid(path, item))

    def archive(self, name, symlink=False):
        path = self.root/"test.tar.gz"
        with tarfile.open(path, "w:gz") as handle:
            item = tarfile.TarInfo(name)
            if symlink:
                item.type = tarfile.SYMTYPE
                item.linkname = "outside.wav"
                handle.addfile(item)
            else:
                item.size = 4
                handle.addfile(item, io.BytesIO(b"test"))
        return path

    def test_archive_paths_and_links_are_rejected(self):
        for name, symlink in (("../escape.wav", False), ("C:\\escape.wav", False), ("link.wav", True)):
            archive = self.archive(name, symlink)
            with patch.object(download_fleurs, "DATA", self.root):
                with self.assertRaises(ValueError):
                    download_fleurs.extract_audio(archive, "en_us", "train")
        self.assertFalse((self.root.parent/"escape.wav").exists())

    def test_normal_archive_extracts_and_can_be_rechecked(self):
        archive = self.archive("train/123.wav")
        with patch.object(download_fleurs, "DATA", self.root):
            self.assertEqual(download_fleurs.extract_audio(archive, "en_us", "train"), 1)
            self.assertEqual(download_fleurs.extract_audio(archive, "en_us", "train"), 1)
        self.assertEqual((self.root/"audio/en_us/train/123.wav").read_bytes(), b"test")


if __name__ == "__main__":
    unittest.main()
