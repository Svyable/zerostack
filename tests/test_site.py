import json
from pathlib import Path
import re
import unittest

from zerostack import fit

ROOT = Path(__file__).resolve().parents[1]


class SiteTests(unittest.TestCase):
    def test_calculator_data_matches_python(self):
        text = (ROOT / "docs" / "fit.mjs").read_text(encoding="utf-8")
        data = json.loads(re.search(r"/\* fit-data \*/(.*)/\* end-fit-data \*/", text, re.S).group(1))
        self.assertEqual(data, {"quants": fit.QUANTS, "kv_types": fit.KV_TYPES, "tiers": fit.TIERS})

    def test_page_is_self_contained(self):
        page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn('from "./fit.mjs"', page)
        # No third-party scripts, fonts, images or trackers: the site practices what it preaches.
        self.assertNotRegex(page, r'src="https?://')
        self.assertNotRegex(page, r'<link[^>]+href="https?://')


if __name__ == "__main__":
    unittest.main()
