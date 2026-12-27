"""Ground semantic search subjects without granting action authority.

A model proposal is at most a read topic. Literal filters, cart authority,
membership and food restrictions are resolved elsewhere. Never treat a
restaurant description, arbitrary model text or inferred numeric value as
evidence. The small alias vocabulary is tied to actual catalogue names.
"""
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ReadTopic:
    query: str = ""
    cuisine: str = ""
    status: Literal["resolved", "unavailable", "unresolved"] = "resolved"
    generic: bool = False


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall(r"[\w\u0900-\u097f]+", text))


def _has(text, pattern):
    """Affirmative occurrences, independent of the model."""
    for match in re.finditer(pattern, text, re.IGNORECASE):
        if not re.search(
            r"\b(?:no|not|without|avoid|excluding|except|don't want|do not want)\s+"
            r"(?:(?:any|anything|something|a|an|some|the)\s+)*$",
            text[:match.start()].replace("’", "'"),
        ) and not re.match(r"\s+(?:nahi|nahin|nhi|mat|नहीं|नही|मत)(?=$|[\s,.;!?।])", text[match.end():]):
            return True
    return False


# Explicit broad availability is a new task; "more/other/those options" is
# intentionally absent: it refers to the current task. Money spans have
# already been removed by the typed price parser before calling this.
_GENERIC = re.compile(
    r"(?:(?:please|now|actually|instead|no)\s+)*"
    r"(?:"
    r"(?:show|find|suggest|recommend|list)\s+(?:(?:me|us)\s+)?"
    r"(?:(?:some|any|all|available)\s+)?(?:(?:other|different)\s+)?(?:foods?|dishes|items|meal options|dinner|lunch|breakfast|something to eat)(?:\s+options?)?"
    r"(?:\s+(?:that is|that's|which is))?(?:\s+available)?"
    r"|(?:anything|any foods?|any dishes|any items|any options|foods?|dishes|items|options?)\s+available"
    r"|available\s+(?:foods?|dishes|items|options?)(?:\s+options?)?"
    r"|what\s+(?:(?:foods?|dishes|items|options?)\s+)?(?:s|is|are)\s+available"
    r"|(?:what|any|some)\s+(?:other|different)\s+(?:foods?|dishes|items|meal options)"
    r"|(?:do you have|is there|are there)\s+(?:anything available|any foods?|any dishes|any items)"
    r"|(?:sab|saare|sare|all)\s+(?:foods?\s+)?options?\s*(?:dikhao|batao|show)?"
    r"|(?:kya|kuchh?|kaunse|kaun sa)\s+(?:kuchh?\s+)?available(?:\s+hai[n]?)?"
    r"|available\s+(?:kya|kuchh?|hai)"
    r"|क्या\s+(?:कुछ\s+)?(?:मिल सकता है|उपलब्ध है)"
    r"|कुछ भी मिल रहा है क्या"
    r"|(?:(?:में|मे)\s+)?कुछ भी चलेगा"
    r"|कुछ खाने के लिए (?:दिखाओ|बताओ|दिखाइए|बताइए)"
    r"|(?:(?:mein|me)\s+)?kuchh? bhi chalega"
    r"|kuchh? khaane ke liye (?:dikhao|batao)"
    r")"
    r"(?:\s+(?:please|hai|hain))?"
)


_NEGATED_CATEGORY = re.compile(
    r"\b(?:no|not|avoid|excluding|except|don't want|do not want)\s+"
    r"(?:(?:any|anything|something|a|an|some|the)\s+)*"
    r"(?:desserts?|sweet(?: food|s)?|meetha|mithai|chinese|south indian|north indian|street food|seafood|healthy)\b"
)


# These are explicit natural-language subjects, not aliases supplied by the
# provider. Match compound food descriptions before their generic components
# (rice cakes / lentil soup are not dessert cakes / arbitrary soup).
_DIRECT_DESCRIPTIONS = (
    (r"\b(?:steamed\s+)?rice\s+(?:cakes?|pancakes?)\s+(?:with|and)\s+lentil\s+(?:soup|stew)\b", "Idli Sambar", ""),
    (r"\b(?:indian\s+)?cottage cheese\s+(?:in|with)\s+(?:a\s+)?tomato\s+(?:sauce|gravy)\b", "Paneer Butter Masala", ""),
    (r"\b(?:sugar rush|sweet tooth|sugary treats?|sugary snacks?|sugary food)\b", "", "Desserts"),
    (r"\b(?:kuchh?|koi)\s+sweet\s+(?:ho\s+ja(?:ye|aye|e)|dish(?:es)?)\b", "", "Desserts"),
    (r"\b(?:chatpata|chatpati|chaat snacks?|savou?ry snacks?|street snacks?)\b|चटपटा|चटपटी", "", "Street Food"),
    (r"\b(?:chawal|chaawal|chaval)\b|चावल", "rice", ""),
)

# Exact script aliases for actual named dish families, not model-supplied
# translations. Longest complete aliases win only when their spans overlap.
# Return an unresolved task for multiple independent names.
_INDIC_DISHES = (
    ("मैसूर मसाला डोसा", "Mysore Masala Dosa"),
    ("मसाला डोसा", "Masala Dosa"),
    ("गुलाब जामुन", "Gulab Jamun"),
    ("रसमलाई", "Rasmalai"), ("रस मलाई", "Rasmalai"),
    ("इडली सांभर", "Idli Sambar"), ("इडली सांबर", "Idli Sambar"),
    ("इडली", "Idli Sambar"),
    ("डोसा", "dosa"),
    ("वड़ा पाव", "Vada Pav"), ("वडा पाव", "Vada Pav"),
    ("पाव भाजी", "Pav Bhaji"), ("पानी पुरी", "Pani Puri"),
    ("बिरयानी", "biryani"),
)


def indic_dish_subject(text):
    """Return unique positive canonical alias and its unconsumed residue."""
    subject = words(text)
    matched = []
    occupied = []
    for literal, canonical in sorted(_INDIC_DISHES, key=lambda row: -len(row[0])):
        pattern = rf"(?<![\w\u0900-\u097f]){re.escape(literal)}(?![\w\u0900-\u097f])"
        for match in re.finditer(pattern, subject):
            start, end = match.span()
            if any(start < b and a < end for a, b in occupied):
                continue
            if re.search(r"(?:^|\s)(?:नहीं|नही|मत|not|no|avoid)\s*$", subject[:start]) or re.match(
                r"\s+(?:नहीं|नही|मत|nahi|nahin)(?=$|\s)", subject[end:]
            ):
                occupied.append((start, end))
                continue
            occupied.append((start, end))
            matched.append(canonical)
    names = set(matched)
    residual = list(subject)
    for start, end in occupied:
        residual[start:end] = " " * (end - start)
    return (next(iter(names)) if len(names) == 1 else None, len(names) > 1, "".join(residual))


# Specific aliases must be checked before broad drinks. Unsupported topics
# remain typed in the conversation rather than becoming a blank generic read.
_CATALOG_SUBJECTS = (
    (r"\b(?:tea|chai|chaye)\b|चाय", "tea"),
    (r"\b(?:coffee|kofi)\b|कॉफी", "coffee"),
    (r"\b(?:juice|jus)\b|जूस|रस\b", "juice"),
    (r"\b(?:lassi)\b|लस्सी", "lassi"),
    (r"\b(?:milk\s*shakes?|smoothies?|lemonade|soft drinks?|cold drinks?|soda water)\b|शेक|नींबू पानी", "beverage"),
    (r"\b(?:beverages?|drinks?|something to drink|something to sip|quench (?:my|our) thirst|peene ko|pine ko|peene ke liye|pine ke liye|peene wala)\b|पीने\s+(?:को|के लिए|वाला)", "beverage"),
    (r"\bsoups?\b|सूप", "soup"),
    (r"\b(?:cakes?|pastries?)\b|केक", "cake"),
    (r"\b(?:rice)\b", "rice"),
)

# Model-only semantic proposals require independent descriptive evidence. A
# more flexible model can resolve variations of a known dish description, but
# cannot introduce an unrelated food or guess a restaurant. These patterns are
# evidence predicates, not prompts or untrusted catalogue content.
_MODEL_DESCRIPTIONS = (
    (r"\b(?:rice cakes?|rice pancakes?)\b", r"\b(?:lentil broth|lentil stew|lentil soup|sambar)\b", "Idli Sambar"),
    (r"\bcumin\b", r"\brice\b", "Jeera Rice"),
    (r"\b(?:savou?ry crepes?|crispy crepes?|thin rice crepes?)\b", r"\bpotato(?:es)?\b", "Masala Dosa"),
    (r"\b(?:cottage cheese|curd cheese)\b", r"\b(?:tomato gravy|tomato sauce|tomato curry)\b", "Paneer Butter Masala"),
    (r"\b(?:puffed bread|fried bread)\b", r"\b(?:chickpea curry|chickpeas)\b", "Chole Bhature"),
)

# Non-topic residue from an actual typed price/quantity/time/spice/diet/
# ingredient/rating clause. Unknown residual words aren't permission to return
# arbitrary food. Keep established broad meal/refinement expressions working.
_FILLER = frozenset({
    'a', 'an', 'the', 'me', 'my', 'us', 'our', 'your', 'you',
    'i', 'it', 'they', 'them', 'this', 'that', 'these', 'those', 'ones',
    'one', 'some', 'something', 'anything', 'whatever', 'any', 'food', 'dish', 'dishes',
    'item', 'items', 'option', 'options', 'available', 'availability', 'meal', 'meals', 'dinner',
    'lunch', 'breakfast', 'snack', 'snacks', 'eating', 'eat', 'show', 'find', 'suggest',
    'recommend', 'list', 'browse', 'look', 'search', 'tell', 'give', 'see', 'want',
    'need', 'would', 'like', 'could', 'can', 'will', 'do', 'does', 'did',
    'have', 'has', 'there', 'here', 'how', 'what', 'which', 'where', 'when',
    'about', 'for', 'of', 'to', 'from', 'at', 'by', 'in', 'on',
    'with', 'and', 'or', 'but', 'then', 'please', 'thanks', 'thank', 'actually',
    'now', 'instead', 'only', 'just', 'same', 'other', 'more', 'another', 'different',
    'also', 'earlier', 'previous', 'previously', 'shown', 'no', 'not', "don't", 'dont',
    'never', 'yes', 'okay', 'ok', 'don', 't', 'doesn', 'didn', 'couldn',
    'won', 'wouldn', 'haven', 'hasn', 'm', 're', 've', 's', 'll',
    'd', 'under', 'below', 'within', 'over', 'above', 'between', 'exactly', 'before',
    'after', 'less', 'than', 'greater', 'least', 'most', 'minimum', 'maximum', 'max',
    'min', 'up', 'down', 'higher', 'lower', 'limit', 'cap', 'budget', 'price',
    'cost', 'rupee', 'rupees', 'rs', 'inr', '₹', 'per', 'each', 'total',
    'whole', 'order', 'cart', 'basket', 'remaining', 'arrive', 'arrives', 'arriving', 'delivery',
    'deliver', 'delivered', 'minutes', 'minute', 'mins', 'hours', 'hour', 'hrs', 'hr',
    'quick', 'quickly', 'fast', 'soon', 'cheaper', 'cheap', 'expensive', 'affordable', 'really',
    'very', 'too', 'rating', 'rated', 'star', 'stars', 'level', 'spice', 'spicy',
    'mild', 'hot', 'light', 'teekha', 'tikha', 'teekhi', 'tikhi', 'veg', 'vegetarian',
    'nonveg', 'non', 'non-veg', 'eggetarian', 'egg', 'jain', 'healthy', 'allergy', 'allergic',
    'allergens', 'allergen', 'avoid', 'without', 'excluding', 'peanuts', 'peanut', 'nuts', 'nut',
    'tree', 'dairy', 'milk', 'free', 'eggs', 'gluten', 'wheat', 'soy', 'shellfish', 'sesame',
    'cashew', 'cashews', 'onion', 'garlic', 'adding', 'add', 'removing', 'remove', 'change',
    'changing', 'making', 'make', 'zero', 'small', 'large', 'two', 'three', 'four',
    'five', 'six', 'seven', 'eight', 'nine', 'ten', 'people', 'persons', 'serving',
    'servings', 'kuch', 'kuchh', 'kya', 'kaise', 'kab', 'kahan', 'dikhao', 'batao',
    'btao', 'hai', 'hain', 'ho', 'jaye', 'milega', 'mil', 'sakta', 'jayega',
    'chahiye', 'mujhe', 'hame', 'hume', 'wala', 'wali', 'aur', 'ab', 'bas',
    'sirf', 'tak', 'ke', 'andar', 'mein', 'se', 'kam', 'upar', 'uper',
    'neeche', 'zyada', 'nahi', 'nahin', 'nhi', 'bilkul', 'mat', 'karna', 'karo',
    'rupaye', 'rupay', 'sasta', 'sasti', 'thoda', 'thodi', 'isse', 'is', 'chalo',
    'achha', 'acha', 'badhiya', 'ठीक', 'है', 'क्या', 'कुछ', 'दिखाओ', 'बताओ',
    'मुझे', 'चाहिए', 'में', 'मिनट', 'के', 'अंदर', 'से', 'कम', 'तक',
    'रुपये', 'और', 'अब', 'सिर्फ', 'नहीं', 'मत', 'मिल', 'सकता', 'मिलेगा',
    'हो', 'जाये', 'get', 'else',
})


# The typed duration parser has already recognized an ETA. These are
# grammatical connectors in supported Roman/Indic Hindi delivery phrases,
# not an inferred food subject or an inferred ETA on their own.
_ETA_CONNECTORS = frozenset({
    "bhitar", "bheetar", "aa", "mai", "ya", "pehle", "pahle", "bhi",
    "aayega", "jaayega", "pahunch", "pahunchega", "tak",
    "भीतर", "आ", "जाएगा", "आएगा", "या", "पहले", "भी", "पहुंच",
})


def _unknown_residue(subject, *, explicit_eta=False, explicit_add_on=False):
    # Digits are validated in their own slot parsers. Don't consider a count,
    # price or rating evidence for a semantic topic.
    tokens = re.findall(r"[\w\u0900-\u097f]+", words(subject))
    filler = _FILLER | _ETA_CONNECTORS if explicit_eta else _FILLER
    if explicit_add_on:
        filler = filler | {"existing", "current"}
    return [t for t in tokens if not t.isdecimal() and t not in filler]


def _canonical_query(query, dishes):
    # Canonical pinned named dish (including variants), or supported word
    # family; no arbitrary free-form model query, restaurant names or IDs.
    needle = words(query)
    if not needle:
        return None
    for dish in dishes.values():
        name = dish["name"]
        base = re.sub(r"\s*\([^)]*\)\s*$", "", name)
        for candidate in (name, base):
            if words(candidate) == needle:
                return candidate
    if any(f" {needle} " in f" {words(row['name'])} " for row in dishes.values()):
        return query
    return None


def _catalogue_topic(query, cuisine, dishes, restaurants):
    if cuisine:
        actual = next((row["cuisine"] for row in restaurants.values() if words(row["cuisine"]) == words(cuisine)), None)
        if actual:
            return ReadTopic(cuisine=actual)
    elif query:
        if _canonical_query(query, dishes):
            return ReadTopic(query=query)
        return ReadTopic(query=query, status="unavailable")
    return ReadTopic(status="unresolved")


_JAIN_GENERAL = re.compile(
    r"(?:(?:please|now)\s+)?(?:(?:show|find|suggest|recommend|list)\s+(?:(?:me|us)\s+)?)?"
    r"(?:(?:mujhe|kuchh?|koi)\s+)?(?:jain|जैन)\s+"
    r"(?:khaana|khana|food|dishes|meal|options?|खाना|भोजन)"
    r"(?:\s+(?:dikhao|batao|hai kya|chahiye|दिखाओ|बताओ|चाहिए))?"
)
_NONVEG_TYPE = re.compile(
    r"(?<!\w)(?:non\s*veg(?:etarian)?|meat\s+only|meat(?=\s+(?:dishes|food|options)))(?!\w)|मांसाहारी|नॉन\s+वेज"
)
_OTHER_DISH_DIET = re.compile(r"(?<!\w)(?:veg|vegetarian|jain|eggetarian|vegan)(?!\w)|शाकाहारी|जैन")
_POSITIVE_TYPE_READ = re.compile(
    r"^(?:(?:hi|hello|hey|namaste)\s+)?(?:(?:please|now)\s+)?"
    r"(?:(?:can|could|would|may)\s+(?:you|i|we)\s+)?"
    r"(?:(?:show|find|suggest|recommend|list|get|have)\b|i\s+(?:want|am\s+looking\s+for)\b)"
)
_BARE_TYPE_PREFIX = re.compile(
    r"(?:(?:please|now|mujhe|kuchh?|koi|some|any|only)\s+)*"
    r"(?:(?:chinese|south indian|north indian|street food|healthy|seafood|biryani)\s+)?"
)


def jain_generic(subject):
    return _JAIN_GENERAL.fullmatch(words(subject)) is not None


def requested_dish_type(subject):
    """Positive browse selection is independent of permissive diet rules.

    Return (required dish type, unresolved type request). Only authored,
    affirmative current read subjects qualify. Non-veg dietary permission
    alone is not a meat-only filter, and ambiguous/negative scopes are not
    silently widened or turned into a write.
    """
    source = unicodedata.normalize("NFKC", subject).casefold().replace("’", "'")
    normalized = words(source)
    matches = list(_NONVEG_TYPE.finditer(normalized))
    if not matches:
        return None, False
    if len(matches) != 1:
        return None, True
    match = matches[0]
    before, after = normalized[:match.start()].strip(), normalized[match.end():].strip()
    remainder = before + " " + after
    if (
        re.search(r"\b(?:if|suppose|imagine|what if|said|says|my friend|my colleague|he wants|she wants|they want)\b", source)
        or re.search(r"\b(?:do not|don t|never)\s+(?:show|find|suggest|recommend|list|want|get|have|order|eat)\b", normalized)
        or re.search(r"\b(?:no|not|without|avoid|exclude)\s*(?:(?:any|some|the|a|an)\s+)*$", before + " ")
        or re.match(r"(?:nahi|nahin|nhi|mat|नहीं|मत)(?:\s|$)", after)
        or _OTHER_DISH_DIET.search(remainder)
        or any(mark in source for mark in ('"', "“", "”", "‘"))
        or re.search(r"(?<!\w)'[^']+'(?!\w)", source)
    ):
        return None, True
    if not (_POSITIVE_TYPE_READ.match(normalized) or _BARE_TYPE_PREFIX.fullmatch(before + (" " if before else ""))):
        return None, True
    return "nonveg", False


_TYPE_GENERAL_PREFIX = re.compile(
    r"(?:(?:hi|hello|hey|namaste)\s+)?(?:(?:please|now)\s+)?"
    r"(?:(?:(?:can|could|would|may)\s+(?:you|i|we)\s+)?"
    r"(?:show|find|suggest|recommend|list|get|have)(?:\s+(?:me|us))?\s+"
    r"|i\s+(?:want|am\s+looking\s+for)\s+)?"
    r"(?:(?:mujhe|kuchh?|koi|some|any|only)\s+)*"
)
_KNOWN_TYPE_INGREDIENT = r"(?:peanuts?|nuts?|tree nuts?|milk|dairy|gluten|wheat|eggs?|soy|soya|shellfish)"
_TYPE_GENERAL_SUFFIX = re.compile(
    r"(?:(?:food|foods|dishes?|items?|meals?|options?|khana|khaana|खाना|भोजन|व्यंजन)(?:\s+|$))?"
    r"(?:(?:please|dikhao|batao|hai kya|chahiye|दिखाओ|बताओ|चाहिए)(?:\s+|$))?"
    rf"(?:(?:without|no|avoid|exclude)\s+{_KNOWN_TYPE_INGREDIENT}"
    rf"(?:\s+(?:and|aur|or)\s+{_KNOWN_TYPE_INGREDIENT})*)?"
)


def explicit_type_generic(subject):
    """Type is the complete subject only when all remaining words are read syntax.

    A type adjective never replaces an unknown requested dish: 'nonveg
    unicorn' and 'nonveg meaning' must keep unresolved semantic residue.
    """
    normalized = words(subject)
    matches = list(_NONVEG_TYPE.finditer(normalized))
    if len(matches) != 1:
        return False
    match = matches[0]
    return bool(
        _TYPE_GENERAL_PREFIX.fullmatch(normalized[:match.start()])
        and _TYPE_GENERAL_SUFFIX.fullmatch(normalized[match.end():].strip())
    )


def explicit_generic(subject, *, excluded=False):
    normalized = words(subject)
    return bool(
        _GENERIC.fullmatch(normalized)
        or jain_generic(subject)
        or (excluded and re.fullmatch(
            r"(?:do you have|is there|are there)\s+anything(?:\s+please)?"
            r"|(?:dusra|doosra|dusri|doosri)\s+kuchh?|kuchh?\s+aur|दूसरा कुछ|कुछ और", normalized,
        ))
    )


def semantic_read_topic(subject, *, query, cuisine, inferred, dishes, restaurants, explicit_eta=False, explicit_add_on=False):
    """Return a bounded semantic patch, or None for ordinary literal filters.

    The user's positive subject is the evidence. Never accept model mode,
    quantities, spend, venue, diet, allergens or other filters from here.
    """
    subject = unicodedata.normalize("NFKC", subject).casefold().replace("’", "'")
    indic, multiple_indic, residue = indic_dish_subject(subject)
    if multiple_indic:
        return ReadTopic(status="unresolved")
    if indic:
        if _NEGATED_CATEGORY.search(subject):
            return ReadTopic(status="unresolved")
        # A separate English named dish, conflicting category or beverage
        # is not evidence that the user selected a single item.
        if query and words(query) != words(indic):
            return ReadTopic(status="unresolved")
        if cuisine and not any(
            words(indic) in words(row["name"]) and words(row["cuisine"]) == words(cuisine)
            for row in dishes.values()
        ):
            return ReadTopic(status="unresolved")
        if any(_has(residue, pattern) for pattern, _ in _CATALOG_SUBJECTS):
            return ReadTopic(status="unresolved")
        return _catalogue_topic(indic, "", dishes, restaurants)

    for pattern, alias_query, alias_cuisine in _DIRECT_DESCRIPTIONS:
        if _has(subject, pattern):
            if alias_cuisine == "Desserts" and any(
                re.search(r"\b(?:sweet(?:s| food)?|desserts?|meetha|mithai)\b", m.group())
                for m in _NEGATED_CATEGORY.finditer(subject)
            ):
                return ReadTopic(status="unresolved")
            # An exact literal dish outranks a broad alias, but not its
            # descriptive component ("rice cakes" is not ordinary rice).
            if query and _canonical_query(query, dishes):
                # Exact positive dish evidence is stronger than an alias.
                return None
            if cuisine and alias_cuisine and words(cuisine) != words(alias_cuisine):
                return None
            return _catalogue_topic(alias_query, alias_cuisine, dishes, restaurants)

    for first, second, canonical in _MODEL_DESCRIPTIONS:
        if not query and not cuisine and _has(subject, first) and _has(subject, second):
            if (
                inferred is not None and inferred.mode == "search"
                and words(inferred.query) == words(canonical)
                and _canonical_query(canonical, dishes)
            ):
                return ReadTopic(query=canonical)
            # A partial literal match ("rice" or "soup") is not sufficient
            # to resolve the full described dish when interpretation fails.
            return ReadTopic(status="unresolved")

    matches = [(pattern, alias) for pattern, alias in _CATALOG_SUBJECTS if _has(subject, pattern)]
    if matches:
        aliases = {alias for _, alias in matches}
        # A specific beverage is a narrower version of the generic family;
        # otherwise unrelated subjects should be clarified, not substituted.
        if "beverage" in aliases and aliases & {"tea", "coffee", "juice", "lassi"}:
            aliases.remove("beverage")
        if len(aliases) > 1:
            return ReadTopic(status="unresolved")
        alias = next(iter(aliases))
        if alias in {"beverage", "tea", "coffee", "juice", "lassi"} and re.search(
            r"\b(?:and|or|aur)\s+(?:some\s+)?(?:food|snacks?|meals?|dishes)\b", subject
        ):
            return ReadTopic(status="unresolved")
        if alias == "rice" and query:
            # Literal fried rice / biryani etc. takes precedence over a
            # broad rice family. No model may narrow a broad rice request.
            return None
        if alias in {"soup", "cake"}:
            # A request for soup with noodles isn't a request for dry noodles.
            if query and alias == "soup" and "noodle" not in words(query) and "noodles" not in words(query):
                return ReadTopic(status="unresolved")
        elif query and alias not in {"rice"}:
            # Dish + beverage is a compound or ambiguous browse subject.
            return ReadTopic(status="unresolved")
        return _catalogue_topic(alias, "", dishes, restaurants)

    rejected_categories = [match.group() for match in _NEGATED_CATEGORY.finditer(subject)]
    if rejected_categories and (
        (not query and not cuisine)
        or (cuisine and any(
            (words(cuisine) in words(phrase))
            or (cuisine == "Desserts" and re.search(r"\b(?:sweet(?:s| food)?|desserts?|meetha|mithai)\b", phrase))
            for phrase in rejected_categories
        ))
    ):
        # Explicitly rejected category with no positive replacement, or
        # contradictory same-category clauses, require clarification.
        return ReadTopic(status="unresolved")
    if explicit_generic(subject):
        return ReadTopic(generic=True)
    if not query and not cuisine and _unknown_residue(subject, explicit_eta=explicit_eta, explicit_add_on=explicit_add_on):
        return ReadTopic(status="unresolved")
    return None
