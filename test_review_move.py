"""Exercise physical curation on disposable archives and paired episode files."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

from review_data import Archive, Entry, NAMES, Shelves
from review_move import curate


class MoveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.library = Shelves(self.root/"library")
        self.category = self.library.root/"motion"/"walking"

    def test_tar_middle_member_only(self):
        path = self.root/"g1.tar.gz"
        names = [f"g1/{i}.csv" for i in range(3)]
        with tarfile.open(path,"w:gz") as archive:
            for i,name in enumerate(names):
                data = bytes([i])*605
                item = tarfile.TarInfo(name)
                item.size = len(data)
                archive.addfile(item,io.BytesIO(data))
        browser = Archive(self.root,"g1")
        try:
            browser.more(2)
            entry = browser.entries[1]
            data = browser.read(entry)
            browser.more(1)
            self.assertEqual(browser.entries[2].key,names[2])
        finally:
            browser.close()
        dest = curate(self.library,self.category,entry,archive=path,payload=data)
        self.assertEqual((dest/"1.csv").read_bytes(),data)
        with tarfile.open(path) as archive:
            self.assertEqual(archive.getnames(),[names[0],names[2]])
            self.assertEqual(archive.extractfile(names[2]).read(),bytes([2])*605)

    def test_zip_preserves_sibling(self):
        path = self.root/"data.zip"
        with zipfile.ZipFile(path,"w") as archive:
            archive.writestr("data/g1/a.npy",b"first")
            archive.writestr("data/g1/b.npy",b"second")
        entry = Entry(NAMES[0],"data/g1/a.npy","g1")
        dest = curate(self.library,self.category,entry,archive=path,payload=b"first")
        self.assertEqual((dest/"a.npy").read_bytes(),b"first")
        with zipfile.ZipFile(path) as archive:
            self.assertEqual(archive.namelist(),["data/g1/b.npy"])
            self.assertEqual(archive.read("data/g1/b.npy"),b"second")

    def test_episode_and_camera_reclassification(self):
        source = self.root/"episode.parquet"
        video = self.root/"episode.mp4"
        source.write_bytes(b"measurements")
        video.write_bytes(b"camera")
        entry = Entry(NAMES[2],"data/chunk-000/episode.parquet","episode")
        first = curate(self.library,self.category,entry,files=[source,video])
        self.assertFalse(source.exists() or video.exists())
        self.assertEqual(first.parent,self.category/NAMES[2])
        trash = curate(self.library,self.library.root/"审核回收站",entry,bundle=first)
        self.assertFalse(first.exists())
        restored = curate(self.library,self.category,entry,bundle=trash)
        self.assertEqual((restored/source.name).read_bytes(),b"measurements")
        self.assertEqual(next(restored.glob("*.mp4")).read_bytes(),b"camera")
