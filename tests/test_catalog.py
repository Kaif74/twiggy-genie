
from genie import db as d
from genie.catalog import Profile, catalogue


def test_catalogue_does_not_borrow_restaurant_word_for_biryani():
    with d.transaction(False) as db:
        user = d.User(profile=Profile(diet="nonveg", city="Mumbai").model_dump(), kind="eval", name="x")
        result = catalogue(db, user, city="Mumbai", query="chicken biryani")
    ids = [did for r in result["restaurants"] for did in r["matching_dish_ids"]]
    assert ids
    for did in ids:
        assert "chicken" in d.DISH[did]["name"].lower()
        assert "biryani" in d.DISH[did]["name"].lower()
        assert "kathi roll" not in d.DISH[did]["name"].lower()


def test_sample_15_has_no_delhi_chicken_biryani_and_never_picks_kathi_roll():
    with d.transaction(False) as db:
        user = d.User(profile=Profile(diet="nonveg", city="Delhi").model_dump(), kind="eval", name="x")
        result = catalogue(db, user, city="Delhi", query="chicken biryani", max_price=500)
    dishes = [d.DISH[did] for r in result["restaurants"] for did in r["matching_dish_ids"]]
    assert all("chicken biryani" in x["name"].lower() for x in dishes)
    assert not any("kathi roll" in x["name"].lower() for x in dishes)
    assert dishes == []


def test_supplied_seed_counts_and_closed_flags():
    assert len(d.REST) == 120
    assert len(d.DISH) == 3000
    assert sum(not r["is_open"] for r in d.REST.values()) == 9
    from genie.catalog import eligible

    assert sum(x["veg_type"] == "veg" for x in d.DISH.values()) == 2032
    assert sum(x["veg_type"] == "egg" for x in d.DISH.values()) == 193
    assert sum(x["veg_type"] == "nonveg" for x in d.DISH.values()) == 775
    assert eligible({"veg_type": "egg"}, "veg") is False
    assert eligible({"veg_type": "egg"}, "eggetarian") is True
    assert eligible({"veg_type": "nonveg"}, "eggetarian") is False
    assert eligible({"veg_type": "veg", "jain_friendly": False}, "jain") is False
    assert eligible({"veg_type": "veg", "jain_friendly": True}, "jain") is True
