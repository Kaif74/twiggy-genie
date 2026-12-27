import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .db import CENTRES, DISH, REST, Problem, Restaurant, select

Diet = Literal["veg", "nonveg", "eggetarian", "jain"]
DishType = Literal["veg", "egg", "nonveg"]
ALLERGENS = {"peanut", "tree_nut", "gluten", "dairy", "egg", "shellfish", "soy"}


def normalize(values):
    aliases = {
        "peanuts": "peanut",
        "groundnut": "peanut",
        "groundnuts": "peanut",
        "eggs": "egg",
        "tree_nuts": "tree_nut",
        "milk": "dairy",
        "soya": "soy",
        "wheat": "gluten",
        "nuts": "nuts",
        "nut": "nuts",
    }
    result = set()
    for name in values:
        k = name.strip().lower().replace("-", "_").replace(" ", "_")
        k = aliases.get(k, k)
        if k == "nuts":
            result.update({"tree_nut", "peanut"})
        elif k in ALLERGENS:
            result.add(k)
        else:
            raise ValueError("Unrecognised allergen. Check the supported categories.")
    return sorted(result)


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )


class Profile(Strict):
    diet: Diet = "nonveg"
    allergens: list[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    budget: int = Field(default=500, ge=0, le=1000000, strict=True)
    address: str = Field(default="", max_length=250)
    lat: float | None = Field(None, ge=-90, le=90)
    lng: float | None = Field(None, ge=-180, le=180)

    @field_validator("allergens")
    @classmethod
    def validate_allergens(cls, v):
        return normalize(v)

    @field_validator("city")
    @classmethod
    def validate_city(cls, v):
        k = v.title().replace("Bangalore", "Bengaluru")
        if k not in CENTRES:
            raise ValueError("Unsupported city")
        return k

    @model_validator(mode="after")
    def coords(self):
        if (self.lat is None) != (self.lng is None):
            raise ValueError("Coordinates require both latitude and longitude")
        return self


class Restrictions(Strict):
    diet: Diet | None = None
    allergens: list[str] = Field(default_factory=list)
    max_total: int | None = Field(None, ge=0, le=1000000, strict=True)
    max_eta: int | None = Field(None, ge=0)

    @field_validator("allergens")
    @classmethod
    def validate_allergens(cls, v):
        return normalize(v)


def combine(old, new):
    if not new:
        return dict(old)
    old = old or {}
    out = {
        **old,
        "allergens": sorted(set(old.get("allergens", []) + new.get("allergens", []))),
    }
    if new.get("diet"):
        ranks = ["jain", "veg", "eggetarian", "nonveg"]
        out["diet"] = min(old.get("diet", "nonveg"), new["diet"], key=ranks.index)
    for k in ("max_total", "max_eta"):
        value = new.get(k)
        if value is not None:
            previous = old.get(k)
            out[k] = value if previous is None else min(previous, value)
    return out


def eligible(d, diet):
    return (
        diet in (None, "nonveg")
        or (diet == "eggetarian" and d["veg_type"] != "nonveg")
        or (d["veg_type"] == "veg" and (diet != "jain" or d["jain_friendly"]))
    )


def travel(p, r):
    x, y = (p["lat"], p["lng"]) if p.get("lat") is not None else CENTRES[p["city"]]
    a, b, dx, dy = map(math.radians, (x, r["lat"], r["lat"] - x, r["lng"] - y))
    km = 12742 * math.asin(
        min(
            1,
            math.sqrt(
                math.sin(dx / 2) ** 2
                + math.cos(a) * math.cos(b) * math.sin(dy / 2) ** 2
            ),
        )
    )
    return math.ceil(km * 3)


def open_ids(db):
    return set(db.scalars(select(Restaurant.id).where(Restaurant.is_open.is_(True))))


def violations(d, profiles, rules, shared=False):
    avoid = set(rules.get("allergens", []))
    for p in profiles:
        avoid.update(p["allergens"])
    if avoid.intersection(d["allergens"]):
        return "ALLERGEN"
    if not eligible(d, rules.get("diet")) or not all(
        eligible(d, p["diet"]) for p in (profiles if shared else profiles[:1])
    ):
        return "DIET"


def catalogue(
    db,
    user,
    restaurant_id=None,
    city=None,
    query="",
    cuisine=None,
    veg_only=False,
    diet=None,
    dish_type: DishType | None = None,
    allergens=None,
    max_price=None,
    min_price=None,
    min_rating=None,
    min_dish_rating=None,
    max_eta=None,
    min_spice=None,
    max_spice=None,
    limit=20,
    offset=0,
    include_closed=False,
    query_scope: Literal["any", "dish"] = "any",
    cart_id=None,
    expected_revision=None,
    quantity=1,
    shared=False,
):
    for bound in (min_price, max_price):
        if bound is not None and (type(bound) is not int or bound < 0):
            raise ValueError("Price bounds must be nonnegative integer rupees.")
    if min_price is not None and max_price is not None and min_price > max_price:
        raise ValueError("Minimum price exceeds maximum price.")
    if min_dish_rating is not None and (not math.isfinite(min_dish_rating) or not 0 <= min_dish_rating <= 5):
        raise ValueError("Dish rating must be from 0 to 5.")
    p = user.profile
    policy_rules = {}
    if cart_id is not None:
        from .policy import cart_read_policy

        if type(quantity) is not int or not 1 <= quantity <= 100:
            raise ValueError("Quantity must be between 1 and 100.")
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 0):
            raise ValueError("Invalid cart revision.")
        policy = cart_read_policy(db, user.id, cart_id, expected_revision, shared)
        p = policy["profile"]
        policy_rules = policy["rules"]
        if city and city.lower().replace("bangalore", "bengaluru") != p["city"].lower():
            raise Problem("CITY", "Outside the delivery city.")
        # A hard cart cap cannot be relaxed by a wider browse filter. A saved
        # profile budget is deliberately not a hard cap at catalogue time.
        if (cap := policy_rules.get("max_total")) is not None:
            unit_cap = cap // quantity
            max_price = unit_cap if max_price is None else min(unit_cap, max_price)
        if (eta_cap := policy_rules.get("max_eta")) is not None:
            max_eta = eta_cap if max_eta is None else min(eta_cap, max_eta)
    elif expected_revision is not None:
        raise ValueError("Cart revision requires cart_id.")
    opened = open_ids(db)
    if restaurant_id and restaurant_id not in REST:
        raise Problem("NOT_FOUND", "Restaurant not found.", 404)
    if diet is not None and diet not in ("veg", "nonveg", "eggetarian", "jain"):
        raise ValueError("Unsupported diet")
    if dish_type is not None and dish_type not in ("veg", "egg", "nonveg"):
        raise ValueError("Unsupported dish type")
    area = (city or p["city"]).lower().replace("bangalore", "bengaluru")
    rules = combine(policy_rules, {"diet": diet, "allergens": normalize(allergens or [])})
    matches = {}
    for rid, r in REST.items():
        if restaurant_id and rid != restaurant_id:
            continue
        if r["city"].lower() != area:
            continue
        if rid not in opened and not (restaurant_id or include_closed):
            continue
        if not restaurant_id and cuisine and cuisine.lower() not in r["cuisine"].lower():
            continue
        if min_rating is not None and r["rating"] < min_rating:
            continue
        matches[rid] = {
            "restaurant_id": rid,
            **{k: v for k, v in r.items() if k != "description"},
            "is_open": rid in opened,
            "travel_minutes": travel(p, r),
            "dishes": [],
        }
    terms = query.casefold().split()
    for did, d in DISH.items():
        r = matches.get(d["restaurant_id"])
        if not r or (cart_id is not None and not r["is_open"]):
            continue
        # A named restaurant can still have an empty filtered menu.
        if cuisine and cuisine.lower() not in r["cuisine"].lower():
            continue
        if min_dish_rating is not None and d["rating"] < min_dish_rating:
            continue
        eta = r["travel_minutes"] + d["prep_minutes"]
        if max_eta != None and eta > max_eta:
            continue
        if max_price is not None and d["price"] > max_price:
            continue
        if min_price is not None and d["price"] < min_price:
            continue
        if min_spice != None and d["spice_level"] < min_spice:
            continue
        if max_spice != None and d["spice_level"] > max_spice:
            continue
        if veg_only and d["veg_type"] != "veg":
            continue
        if dish_type is not None and d["veg_type"] != dish_type:
            continue
        if violations(d, [p], rules):
            continue
        # Chat's typed dish query must not be satisfied by a restaurant
        # or category substring. Preserve broad matching for existing API/MCP clients.
        fields = (d["name"],) if query_scope == "dish" else (r["name"], r["cuisine"], d["name"])
        if not any(all(t in field.casefold() for t in terms) for field in fields):
            continue
        r["dishes"].append({**d, "dish_id": did, "eta_minutes": eta})
    for r in matches.values():
        r["dishes"].sort(key=lambda d: (-d["rating"], d["price"], d["id"]))
    if restaurant_id:
        if not matches:
            raise Problem("CITY", "Restaurant outside delivery city.")
        r = matches[restaurant_id]
        dishes = r.pop("dishes")
        return {"restaurant": r, "dishes": dishes, "count": len(dishes)}
    results = []
    for r in matches.values():
        if not r["dishes"]:
            continue
        ds = r.pop("dishes")
        best = min(ds, key=lambda d: (d["price"], d["eta_minutes"]))
        results.append(
            {
                **r,
                "price": best["price"],
                "eta_minutes": best["eta_minutes"],
                "matching_dish_ids": [d["id"] for d in ds],
                "sample": best,
            }
        )
    results.sort(key=lambda r: (-r["rating"], r["eta_minutes"], r["id"]))
    return {
        "restaurants": results[offset : offset + limit],
        "count": len(results),
        "next_offset": offset + limit if len(results) > offset + limit else None,
    }
