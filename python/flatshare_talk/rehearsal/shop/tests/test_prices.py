import time
import unittest

from shop import prices

CASES = [("0", 0), ("1", 100), ("12.5", 1250), ("12.50", 1250), ("$3.07", 307), (".99", 99)]


class Prices(unittest.TestCase):
    pass


def case(text, value, both):
    def test(self):
        time.sleep(1)  # as slow as a test that starts a service
        self.assertEqual(prices.cents(text), value)
        if both:
            self.assertEqual(prices.cents(prices.show(value)), value)

    return test


for number, (text, value) in enumerate(CASES * 3):
    setattr(Prices, f"test_price_{number:02d}", case(text, value, number >= len(CASES)))
