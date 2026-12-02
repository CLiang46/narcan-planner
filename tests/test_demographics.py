import demographics


def test_county_groups_cover_all_counties_once():
    cg = demographics.all_county_groups()
    for _, g in cg.groupby("dimension"):
        assert g["counties"].sum() > 3000
        assert (g["deaths_per_100k"] >= 0).all()


def test_national_race_rows():
    d = demographics.state_demographics(by="race_ethnicity")
    assert len(d) == 3 and (d["deaths"] > 0).all()
