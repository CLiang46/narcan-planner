import pandas as pd

import existing


def test_combine_upload_overrides_public():
    pub = pd.DataFrame({"fips": ["42001", "42003"], "kits": [10, 20]})
    up = pd.DataFrame({"fips": ["42001", "06037"], "kits": [99, 5]})
    kits, cov = existing.combine(pub, up)
    assert kits["42001"] == 99 and cov["42001"] == "uploaded"
    assert kits["42003"] == 20 and cov["42003"] == "public data"
    assert "04013" not in kits.index


def test_combine_empty():
    kits, cov = existing.combine(None, None)
    assert kits.empty and cov.empty
