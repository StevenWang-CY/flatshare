import shutil
import tempfile
import time
import unittest
from pathlib import Path

from shop import db, orders


class Orders(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        copy = Path(folder.name) / "shop.db"
        shutil.copy(db.PATH, copy)
        self.connection = db.connect(copy)
        self.addCleanup(self.connection.close)
        time.sleep(1)

    def test_total(self):
        order = orders.place(self.connection, "Ada", [("tea", 2, 450), ("cup", 1, 1200)])
        self.assertEqual(orders.total(self.connection, order), 2100)

    def test_discount(self):
        order = orders.place(self.connection, "Ada", [("tea", 1, 999)], discount=10)
        self.assertEqual(orders.total(self.connection, order), 899)
