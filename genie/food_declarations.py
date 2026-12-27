"""Conservative, user-text-only food declaration interpretation.

An avoidance claim is not a positive order action. Unsupported declarations
stay unresolved; only explicit, scoped corrections can retract those holds.
The catalogue cannot establish medical suitability or cross-contamination.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from .catalog import normalize
from .money import parse_money

_ALIASES = {
    "moongfali": "peanut", "mungfali": "peanut", "moongphali": "peanut",
    "mungphali": "peanut", "मूंगफली": "peanut", "मूँगफली": "peanut",
    "doodh": "milk", "dudh": "milk", "दूध": "milk",
    "अंडे": "egg", "अंडा": "egg", "अण्डे": "egg", "अण्डा": "egg",
    "anda": "egg", "ande": "egg", "til": "sesame", "तिल": "sesame",
    "गेहूं": "wheat", "गेहूँ": "wheat", "gluten": "gluten",
    "सोया": "soy", "सोयाबीन": "soy", "काजू": "cashews", "काजु": "cashews",
    "kaju": "cashews", "बादाम": "almonds", "badam": "almonds",
    "प्याज": "onion", "प्याज़": "onion", "लहसुन": "garlic",
    "pyaaz": "onion", "pyaz": "onion", "lahsun": "garlic", "lehsun": "garlic",
    "एलर्जी": "allergy", "एलरजी": "allergy", "alergic": "allergic",
    "alergy": "allergy", "allergik": "allergic", "allergi": "allergy",
    "मुझे": "mujhe", "मेरे": "mere", "और": "aur", "या": "or",
    "से": "se", "है": "hai", "नहीं": "nahi", "नही": "nahi",
    "बिल्कुल": "bilkul", "बिना": "bina", "के": "ke",
    "शाकाहारी": "vegetarian", "शुद्ध": "pure", "जैन": "jain",
    "वीगन": "vegan", "मैं": "main", "हूँ": "hoon", "हूं": "hoon",
    "खाता": "khata", "खाती": "khati", "सकता": "sakta", "सकती": "sakti",
    "खा": "kha", "खा सकता": "kha sakta", "खा सकती": "kha sakti",
    "मत": "mat", "डालना": "dalna", "डालो": "dalo", "डालिए": "daliye",
    "देना": "dena", "दो": "do", "दीजिए": "dijiye", "रखना": "rakhna",
    "लेकिन": "lekin", "मगर": "magar",
    # Only normalize common food-reaction words/grammar, not a diagnosis.
    "खाने": "khane", "पीने": "peene", "रैश": "rash",
    "चकत्ते": "rash", "खुजली": "itching",
    "परेशानी": "pareshani", "समस्या": "problem",
    "तकलीफ़": "takleef", "तकलीफ": "takleef",
    "परहेज़": "parhez", "परहेज": "parhez",
    "हो": "ho", "होता": "hota", "होती": "hoti", "होते": "hote",
    "जाता": "jata", "जाती": "jati", "जाते": "jate", "हैं": "hain",
    "कोई": "koi", "क्या": "kya", "अगर": "agar", "यदि": "yadi",
    "मेरी": "meri", "हमारे": "hamare", "हमारी": "hamari",
    "दोस्त": "dost", "बेटा": "beta", "बेटी": "beti", "बच्चा": "bachcha",
    "बच्ची": "bachchi", "माँ": "maa", "पिता": "pita", "पति": "pati", "पत्नी": "patni",
    "हमें": "hume", "हमको": "hamko", "मुझको": "mujhko", "को": "ko",
    "बहुत": "bahut", "दिक्कत": "dikkat", "काफ़ी": "kaafi", "काफी": "kaafi",
}
_WORD = r"\w\u0900-\u097f"
_ALIAS_PATTERN = re.compile(
    rf"(?<![{_WORD}])(?:"
    + "|".join(map(re.escape, sorted(_ALIASES, key=len, reverse=True)))
    + rf")(?![{_WORD}])"
)
# Treat these as credible reaction/avoidance cues only in food-related
# grammar. A bare "problem" or ingredient name is not a declaration.
_REACTION_QUALIFIED = r"(?:allergic|severe|serious|adverse|bad|strong|food)\s+reactions?"
_REACT_ADVERSE = r"react(?:s|ed)?\s+(?:badly|adversely|severely|poorly)"
_ROMAN_SYMPTOM = r"(?:rash(?:es)?|hives|itching|swelling|problem|takleef|pareshani|dikkat)"
_ROMAN_EXPOSURE = r"(?:(?:khane|khaane|peene|pine)\s+)?se"
_ROMAN_INTENSITY = r"(?:(?:koi|bahut|bohot|kaafi|zyada|thodi)\s+)?"
_ROMAN_SELF = r"(?:mujhe|mujhko|mere ko|hume|hame|hamko|humko)"
_ROMAN_REACTION_CUE = rf"{_ROMAN_EXPOSURE}\s+{_ROMAN_INTENSITY}{_ROMAN_SYMPTOM}"
_SCOPE_CUE = re.compile(
    r"\b(?:allerg\w*|intoleran\w*|celiac|coeliac|vegan|vegetarian|eggetarian|jain|hives|anaphylaxis|rash|swelling|throat\s+swells?|gets?\s+sick|got\s+sick|makes?\s+me\s+sick|difficulty breathing|can't breathe)\b"
    rf"|\b{_REACTION_QUALIFIED}\b|\b{_REACT_ADVERSE}\b|\b{_ROMAN_REACTION_CUE}\b"
    r"|\bse\s+(?:parhez|parheiz)\b"
)
_ROMAN_ADVERSE = re.compile(
    rf"^{_ROMAN_SELF}\s+(?P<food>[^.;!?]{{1,80}}?)\s+"
    rf"{_ROMAN_EXPOSURE}\s+{_ROMAN_INTENSITY}{_ROMAN_SYMPTOM}\s+"
    r"(?:ho\s+(?:ja(?:a)?t[iea])|hot[iea])\s+(?:hai|hain|h)$"
)
_ROMAN_AVOID = re.compile(
    rf"^(?:(?:{_ROMAN_SELF}|main)\s+)?(?P<food>[^.;!?]{{1,80}}?)\s+"
    r"se\s+(?:parhez|parheiz)\s+(?:hai|hain|h)$"
)
# Clearly unrelated subjects cannot be recast as unknown ingredients by
# a qualified reaction phrase. Do not apply this to mixed ingredient lists.
_NON_FOOD_REACTION_TARGET = re.compile(
    r"(?:(?:the|this|that|your|our|my)\s+)?"
    r"(?:app(?:lication)?|website|news|messages?|notifications?|payment(?: process)?|"
    r"delivery(?: delay| time| process)?|prices?|customer service|service delay)"
)
_INGREDIENT_ADD_EXCLUSION = (
    r"\b(?:without\s+adding|(?:do\s+not|don't|must\s+not|never)\s+add)\s+"
    r"(?:(?:any|some|all|the)\s+)?(?:anything|foods?|dishes?|items?|something)\s+"
    r"(?:with|containing|made\s+with)\s+"
)
_RESTRICTION_REF = re.compile(
    r"\b(?:no|without|avoid|exclude)\s+(?:any\s+)?(?:peanuts?|dairy|milk|nuts?|eggs?|gluten|soy|shellfish|sesame|cashews?)\b"
    r"|\b(?:cannot|can't|don't|do not|shouldn't|should not|mustn't|must not)\s+(?:eat|have|consume|tolerate)\b"
    r"|\bstay\s+away\s+from\b"
    r"|\b(?:do\s+not|don't|must\s+not|should\s+not|never)\s+(?:give|serve|bring)\s+"
    r"(?:(?:me|us)\s+)?(?:(?:any|some)\s+)?"
    r"(?:(?:anything|foods?|dishes?|items?|something)\s+(?:with|containing|made\s+with)\s+)?"
    r"(?:peanuts?|dairy|milk|nuts?|eggs?|gluten|soy|shellfish|sesame|cashews?|almonds?|onion|garlic)\b"
    r"|\b(?:peanuts?|dairy|milk|egg|gluten|soy|shellfish|sesame|cashews?)\s+"
    r"(?:mat|nahi|nahin)\s+(?:dalna|daalna|dalo|daliye|dena|do|dijiye|rakhna)\b"
    + "|" + _INGREDIENT_ADD_EXCLUSION
    + r"|\b(?:which|that)\s+(?:does(?:n't|\s+not)|do(?:n't|\s+not)|must\s+not|should\s+not)\s+"
    r"(?:contain|include|have|use)\b"
)
_DENIED = re.compile(
    r"\b(?:not|never|no longer)\s+(?:actually\s+)?(?:allergic|intolerant|(?:a\s+)?vegetarian|vegan|jain|eggetarian)\b"
    r"|\b(?:allergy|allergic|intolerance)\s+(?:bilkul\s+)?(?:nahi|nahin|not)\b"
    r"|\bno\s+(?:(?:known|food)\s+)*allerg(?:y|ies)\s+to\b"
    r"|\bno\s+(?:known\s+)?(?:peanuts?|dairy|milk|eggs?|gluten|soy|shellfish|nuts?|sesame|cashews?)\s+allerg(?:y|ies)\b"
    r"|\b(?:don't|do not)\s+have\s+(?:(?:an?|any)\s+)?(?:\w+\s+allergy|allergy\s+to)\b"
    r"|\b(?:ignore|clear|forget|remove|erase|retract)\s+(?:my|our|the)\s+.{0,65}\ballerg\w*\b"
    r"|\b(?:do(?:es)? not|don't|doesn't|never)\s+(?:give|cause|trigger|make)\s+(?:me|us)\s+(?:hives|rash|itching|swelling|sick)\b"
    r"|\b(?:do not|don't|never)\s+(?:get|have|experience)\s+(?:hives|rash|itching|swelling|sick)\b"
    r"|\b(?:no|not experiencing|not having)\s+(?:hives|rash|itching|swelling|difficulty breathing)\b"
    rf"|\b(?:do(?:es)? not|don't|doesn't|never)\s+(?:get|have|experience)\s+(?:an?\s+)?{_REACTION_QUALIFIED}\b"
    rf"|\b(?:no|not experiencing|not having)\s+(?:an?\s+)?{_REACTION_QUALIFIED}\b"
    r"|\b(?:no|not experiencing|not having)\s+(?:an?\s+)?reactions?\s+(?:to|from|after eating)\b"
    r"|\b(?:do(?:es)? not|don't|doesn't|never)\s+(?:get|have|experience)\s+(?:an?\s+)?reactions?\b"
    rf"|\b(?:do(?:es)? not|don't|doesn't|never)\s+{_REACT_ADVERSE}\b"
    rf"|\b{_ROMAN_SYMPTOM}\s+(?:bilkul\s+)?(?:nahi|nahin)\b"
    r"|\b(?:parhez|parheiz)\s+(?:bilkul\s+)?(?:nahi|nahin)\b"
)

# Only clearly non-ingredient topics qualify for conversational rejection.
# Single-word ingredients (chicken, paneer, nuts, sugar, etc.) are not on
# this list; an unrecognized exclusion remains unresolved. Use a bounded
# grammar of definite prepared dishes, not arbitrary catalogue data, to
# avoid an untrusted or ingredient-like menu name broadening this exception.
_TOPIC_NAMES = frozenset({
    "biryani", "biryanis", "dosa", "dosas", "idli", "idlis",
    "dessert", "desserts", "sweet", "sweets", "mithai", "meetha",
    "drink", "drinks", "beverage", "beverages", "tea", "chai", "coffee",
    "cold coffee", "juice", "lassi", "soup", "soups", "pizza", "pizzas",
    "burger", "burgers", "noodles", "thali", "thalis", "paratha", "parathas",
    "बिरयानी", "दोसा", "डोसा", "इडली", "मिठाई", "चाय", "कॉफी", "जूस",
    "लस्सी", "सूप", "पिज्जा", "बर्गर",
    "aloo paratha", "bhel puri", "butter chicken", "chettinad chicken",
    "chicken kathi roll", "chilli paneer", "chocolate brownie", "chole bhature",
    "crab masala", "dabeli", "dal makhani", "egg biryani", "egg fried rice",
    "fish fry", "fruit custard", "grilled chicken bowl", "gulab jamun",
    "hyderabadi chicken biryani", "idli sambar", "jeera rice", "kadai paneer",
    "kung pao chicken", "lemon rice", "masala dosa", "medu vada",
    "millet khichdi", "mutton biryani", "mysore masala dosa", "paneer biryani",
    "paneer butter masala", "paneer tikka salad", "pani puri", "pav bhaji",
    "peanut chikki", "prawn curry", "quinoa salad", "rasmalai", "rava upma",
    "rogan josh", "schezwan fried rice", "sprouts chaat", "vada pav",
    "veg dum biryani", "veg hakka noodles", "veg manchurian", "veg thali",
})
_TOPIC_ALTERNATION = "|".join(map(re.escape, sorted(_TOPIC_NAMES, key=lambda n: (-len(n), n))))
# A requested dish type is a category preference, not an ingredient name.
# Use a bounded nonmedical topic shape; the existing conjunction handling
# preserves any subsequent true ingredient exclusion.
_NONVEG_TOPIC = (
    r"(?:non[ -]?veg(?:etarian)?|मांसाहारी|नॉन\s+वेज)"
    r"(?:\s+(?:chinese|south indian|north indian|street food|seafood|healthy))?"
    r"(?:\s+(?:food|dishes?|meals?|items?|options?|khana|khaana|खाना))?"
)
_ORDINARY_TOPIC_REJECTION = re.compile(
    rf"(?<![\w\u0900-\u097f])no\s+(?:any\s+)?(?:{_TOPIC_ALTERNATION}|{_NONVEG_TOPIC})(?![\w\u0900-\u097f])"
    r"(?=\s*(?:$|[.,;!?]|\b(?:and|or|aur|under|over|below|above|within|from|"
    r"please|today|thanks|instead|any|but|lekin|magar|for)\b|"
    r"(?:under|over|below|above|within)(?=\s*₹?\s*\d)))"
)
_NON_FOOD_LIMIT = re.compile(
    r"\bno\s+(?:(?:price|spend(?:ing)?|budget|cost|money|time|delivery|eta)\s+"
    r"(?:limit|cap|ceiling|restriction)|(?:upper|lower)\s+(?:price|budget)\s+(?:limit|cap))\b"
)
_NO_CART_WRITE = re.compile(
    r"\b(?:without|no)\s+(?:(?:automatically|immediately)\s+)?adding\s+"
    r"(?:anything|it|this|that|any\s+(?:item|dish|food))(?:\s+to\s+(?:my|the|our)\s+cart)?"
    r"(?:\s+please)?(?=\s*(?:$|[.,;!?]|\band\s+(?:no|without|avoid|exclude)\b))"
)
# "Avoid showing my favourite" is a refusal to display order history,
# not the name of an unknown ingredient. Match only the complete
# non-medical clause; never discard a subsequent food restriction.
_NON_FOOD_HISTORY_DISPLAY = re.compile(
    r"(?:please\s+)?avoid\s+(?:showing|displaying|recommending|suggesting|listing|telling me about)\s+"
    r"(?:my|our)\s+(?:usual(?:\s+(?:order|dish|meal))?|favou?rites?(?:\s+(?:dish|food|order|meal))?"
    r"|(?:last|previous|past)\s+orders?|(?:order|purchase)\s+history)(?:\s+please)?"
)
# The exact pronoun-only negated REMOVE clause is cart state, not an
# ingredient named "hata" (remove). Text is already normalized, including
# Indic मत/दो -> mat/do. Never match a named food or a longer medical claim.
_NON_FOOD_CART_OPT_OUT = re.compile(
    r"(?:(?:please|actually|now)\s+)*(?:isko|ise|isey|इसको|इसे)\s+"
    r"(?:(?:hata|हटा)\s+mat\s*do|mat\s+(?:hatao|hata\s*do|हटाओ|हटा\s*do))"
    r"(?:\s+please)?"
)
# A complete conversational refusal to revise an order/filter is not an
# ingredient named "change", "nothing else", or "more". Keep this strictly
# bounded: "no more sesame", "allergic to change", and an unconsumed list
# such as "no change and sesame" are not covered by this exception.
_NON_FOOD_CONVERSATION_REFUSAL = re.compile(
    r"(?:(?:please|actually)\s+)?(?:no\s*,\s*){0,2}no\s*,?\s+"
    r"(?:"
    r"(?:(?:other|more)\s+)?(?:changes?|modifications?|adjustments?|updates?|switch)"
    r"(?:\s+(?:needed|required|necessary|mat karo|nahi(?:\s+chahiye)?|karna|karo|kar do))?"
    r"(?:\s+(?:in|to|for)\s+(?:(?:my|the|this|our)\s+)?(?:saved\s+)?"
    r"(?:cart|basket|order|budget|limit|filters?|preferences?|diet))?"
    r"|(?:filter|budget|cart|order|preference)\s+changes?"
    r"|other\s+filters?|(?:extra|new)\s+items?"
    r"|(?:just\s+)?keep\s+(?:it|this|that|what (?:i|we) have|(?:the )?same (?:cart|basket|order))"
    r"|(?:do not|don't|never)\s+cancel\s+(?:it|(?:my|our|the|this)\s+order)"
    r"|nothing(?:\s+else)?|more(?:\s+(?:items?|food|dishes?))?|need\s+now|wait"
    r"|(?:koi|kuch|कुछ)\s+(?:change|changes|badlav|बदलाव)(?:\s+nahi)?"
    r"|(?:kuch(?:\s+aur)?|कुछ(?:\s+aur)?|abhi)\s+nahi"
    r"|(?:badlav|बदलाव)(?:\s+nahi)?|बस"
    r")"
    r"(?:\s*,?\s+(?:please(?:\s+ji)?|thanks|thank you|for now|right now|today)){0,3}"
)
# A mixed declaration may start with a no-change acknowledgement followed
# by an independently expressed action or restriction. A bare ingredient
# after the conjunction is not independent evidence and must stay in the
# conservative ingredient-list parser.
_DISCOURSE_BOUNDARY = re.compile(r"[,;.!?]+|\b(?:and|aur|but|however|lekin|magar)\b")
# Spoken repair requests omit punctuation ("no change just add it").
# Only a separate explicit Add head can delimit an exact non-food refusal
# without a separator. A negative head is non-food only when its object is
# a bare cart pronoun; a named ingredient still needs conservative analysis.
# This leaves the entire original action subject and commerce guard intact.
_ADD_REPAIR_BOUNDARY = re.compile(
    r"\s+(?=(?:(?:just|only|bas|please|actually|then)\s+){0,4}"
    r"(?:add\s+\S|(?:don't|do not|never)\s+add\s+(?:it|this|that)"
    r"(?=\s*(?:$|[,;.!?]|\b(?:and|aur|but)\b))))"
)
_INDEPENDENT_REQUEST = re.compile(
    r"^(?:(?:just|only|bas|please|actually|then)\s+)*"
    r"(?:i|we|main|mujhe|mujhko|mere ko|hume|add|order|show|find|browse|"
    r"get|remove|swap|replace|no|without|avoid|exclude|allergic)\b"
)
_POSTFIX_FOOD_EXCLUSION = re.compile(
    r"\b(?:mat|nahi|nahin)\s+(?:dalna|daalna|dalo|daliye|dena|do|dijiye|rakhna)\b"
)
# "Only if it is free" is a price condition, not a claim about an
# ingredient named "is-free". Require a complete final price predicate.
# Never consume "free of/from X" or an explicit medical clause.
_FREE_PRICE_CONDITION = re.compile(
    r"\b(?:only\s+)?if\s+(?:(?:it\s+is|it's|(?:the\s+)?(?:meal|order|delivery|shipping)\s+is)\s+free"
    r"|(?:delivery|shipping)\s+free|free\s+(?:delivery|shipping))\s*$"
)
_MEDICAL_SCOPE = re.compile(
    r"\b(?:allerg\w*|intoleran\w*|reaction|hives|anaphylaxis|rash|medical|doctor|"
    r"cannot\s+eat|can't\s+eat|makes?\s+(?:me|us)\s+sick|"
    r"due\s+to\s+(?:an?\s+)?(?:allergy|intolerance))\b"
)
_NEW_REQUEST = re.compile(
    r"(?:(?:any|some|all)\s+)?(?:other|another|different|what|which|how|show|find|list|"
    r"recommend|suggest|give|get|would|could|can|please|want|try|add|order|"
    r"see|display|available|under|over|within|only|just|then|no|without|avoid|exclude)\b"
)


def _without_cart_opt_out(subject):
    """Mask only a complete, separated cart opt-out before ingredient parsing.

    Separate punctuation/conjunctions solely to identify the exact non-food
    clause. Leave every other segment intact, including unknown ingredients,
    genuine medical scope, and the normal declaration clause parser.
    """
    parts = re.split(r"([,;.!?]+|\b(?:and|aur|but|however|lekin|magar)\b)", subject)
    removed = set()
    for i in range(0, len(parts), 2):
        clause = parts[i].strip()
        if _MEDICAL_SCOPE.search(clause) or not _NON_FOOD_CART_OPT_OUT.fullmatch(clause):
            continue
        removed.add(i)
        # Drop only the separator adjoining the removed clause, so a reverse
        # mixed declaration does not acquire a trailing ingredient connector.
        if any(j not in removed and parts[j].strip() for j in range(0, i, 2)):
            removed.add(i - 1)
        elif i + 1 < len(parts):
            removed.add(i + 1)
    return "".join(" " if i in removed else part for i, part in enumerate(parts))


def _without_non_food_scope(clause):
    """Remove just scoped non-food negation cues from declaration input.

    Preserve coordinated ingredient lists and any credible medical context.
    This is not a browse resolver or a retraction of existing cart policy.
    """
    clause = _NON_FOOD_LIMIT.sub(" ", clause)
    clause = _NO_CART_WRITE.sub(" ", clause)
    # Do not reinterpret medical restrictions on a prepared dish as a
    # preference. Explicit statements like "allergic to biryani" hold.
    if _MEDICAL_SCOPE.search(clause):
        return clause
    clause = _FREE_PRICE_CONDITION.sub(" ", clause)
    if (
        _NON_FOOD_HISTORY_DISPLAY.fullmatch(clause.strip(" ,.;!?"))
        or _NON_FOOD_CONVERSATION_REFUSAL.fullmatch(clause.strip(" ,.;!?"))
    ):
        return " "
    # A disjunction such as "no biryani or peanuts" retains the
    # exclusion cue for peanuts. A new positive request does not inherit it.
    while match := _ORDINARY_TOPIC_REJECTION.search(clause):
        tail = clause[match.end():]
        conjunction = re.match(r"\s*(?:,\s*(?:(?:and|or|aur)\s+)?|\b(?:and|or|aur)\s+)", tail)
        if conjunction and not _NEW_REQUEST.match(tail[conjunction.end():].lstrip()):
            clause = clause[:match.start()] + "no " + tail[conjunction.end():]
        else:
            clause = clause[:match.start()] + " " + tail
    return clause


_CONTRAST = re.compile(
    r"[.;!?]+|\b(?:but|however|lekin|magar)\b|"
    # A punctuation-separated explicit affirmative placement is its own
    # discourse clause. Allow a spoken, initial bare No without comma,
    # not a word in a medical statement. A preceding real exclusion must
    # not consume "yes" as another ingredient. Raw checkout is unchanged.
    r"(?:,\s*|(?<=^no)\s+)(?=(?:yes|yeah|yep|haan|ha|हाँ|हां)\s*,?\s+"
    r"(?:please\s+)?(?:place|confirm)\s+(?:it|(?:my|the|this|our)\s+order)\b)"
    r"|"
    r"(?:,|\b(?:and|aur)\b)\s*(?=(?:i|we|they|he|she|my|our|please|then|actually)\b)"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=(?:peanuts?|dairy|milk|eggs?|gluten|soy|shellfish|sesame|nuts?|cashews?)\s+(?:(?:is|are)\s+)?(?:fine|ok(?:ay)?|allowed|safe|chalega)\b)"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=(?:actually\s+)?(?:allerg(?:y|ic)\s+to|no\b|without\b|avoid\b|exclude\b))"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=(?:(?:do not|don't|must not|should not)\s+(?:give|serve|include|contain)\b))"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=just\s+(?:food|foods|dishes?|desserts?|options?|items?|meals?|"
    r"checking|show|find|list|suggest|recommend|want|need|browsing|looking)\b)"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=(?:delivery(?:\s+time)?|eta|arrives?|delivered)\s+"
    r"(?:within|under|below|before|in|at\s+most|no\s+more\s+than)\b)"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=(?:(?:dish|restaurant|venue)\s+)?(?:ratings?|rated|stars?)\s+"
    r"(?:at\s+least|minimum|above|over|greater\s+than|at\s+most|below|under|around)\b)"
    r"|(?<=hai)\s+aur\s+(?=[^.?!;]*\bse\s+(?:bhi\s+)?allergy\b)"
)
# A distinct positive cuisine/category request must consume the complete
# bounded subject, not just a prefix of an ingredient such as Chinese
# cabbage, nor a bare ambiguous coordinated avoidance. Only the food
# extractor is split; the untouched user turn still goes to browse/commerce.
_BROWSE_CATEGORY = (
    r"(?:chinese|चाइनीज|चाइनीज़|north indian|south indian|street food|seafood|biryani|"
    r"healthy|desserts?|sweets?|meetha|mithai)"
)
_BROWSE_AMOUNT = (
    r"(?:(?:₹|rs\.?|inr)\s*)?"
    r"(?:\d(?:[\d,]*\d)?(?:\.\d+)?"
    r"|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)"
    r"(?:[ -]+(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)){0,5})"
    r"(?:\s+(?:rupees?|rupaye|rs\.?|inr))?"
)
_BROWSE_PRICE = (
    rf"(?:(?:under|below|within|above|over|at most|at least)\s+{_BROWSE_AMOUNT}"
    rf"|between\s+{_BROWSE_AMOUNT}\s+and\s+{_BROWSE_AMOUNT}"
    rf"|{_BROWSE_AMOUNT}\s+(?:se\s+(?:kam|कम|neeche|नीचे)|ke\s+(?:andar|अंदर|under)|tak|तक))"
)
_POSITIVE_CATEGORY_BROWSE = re.compile(
    rf"(?:(?P<quantifier>any|some|kuchh?|koi|कुछ|कोई)\s+)?{_BROWSE_CATEGORY}"
    r"(?:\s+(?P<noun>food|dishes?|meals?|options?|items?|khana|khaana|खाना))?"
    rf"(?:\s+(?P<price>{_BROWSE_PRICE}))?"
    r"(?:\s+(?P<verb>dikhao|दिखाओ|show me|available(?:\s+hai\s+kya)?|"
    r"hai\s+kya|mil\s+sakta\s+hai))?(?:\s+please)?"
)
_EXPLICIT_AVOIDANCE_HEAD = re.compile(r"\b(?:no|without|avoid(?:ing)?|exclude(?:ing)?)\s+")
_NEW_RESTRICTION_TAIL = re.compile(
    r"\s+(?=(?:no|without|avoid|exclude|allergic\s+to)\b)"
)


def _without_conversation_refusal(subject):
    """Mask only complete acknowledgements, never the next food declaration."""
    if _NON_FOOD_CONVERSATION_REFUSAL.fullmatch(subject.strip(" ,.;!?")):
        return " "
    for boundary in _DISCOURSE_BOUNDARY.finditer(subject):
        if not _NON_FOOD_CONVERSATION_REFUSAL.fullmatch(subject[:boundary.start()].strip(" ,.;!?")):
            continue
        suffix = subject[boundary.end():].strip()
        if (
            _INDEPENDENT_REQUEST.match(suffix) or _SCOPE_CUE.search(suffix)
            or _RESTRICTION_REF.search(suffix) or _POSTFIX_FOOD_EXCLUSION.search(suffix)
        ):
            return suffix
    for boundary in _ADD_REPAIR_BOUNDARY.finditer(subject):
        if _NON_FOOD_CONVERSATION_REFUSAL.fullmatch(subject[:boundary.start()].strip(" ,.;!?")):
            return subject[boundary.end():].strip()
    return subject


def _positive_category_clause(clause):
    read = _POSITIVE_CATEGORY_BROWSE.fullmatch(clause)
    if read:
        return read.groupdict()
    # Reuse exact typed monetary evidence for compact/other supported price
    # grammar; every non-price word must still be a complete positive
    # category phrase. This is classification only, never price authority.
    parsed = parse_money(clause)
    if parsed.money is None or parsed.error or not parsed.explicit_comparator:
        return None
    residue = " ".join(parsed.residue.split()).strip(" ,.;!?")
    read = _POSITIVE_CATEGORY_BROWSE.fullmatch(residue)
    return {**read.groupdict(), "price": True} if read else None


def _separate_positive_category_browse(subject):
    """Keep a new bounded browse clause out of a preceding avoidance list."""
    boundaries = []
    for boundary in _DISCOURSE_BOUNDARY.finditer(subject):
        if boundary.group() not in (",", "and", "aur"):
            continue
        suffix = subject[boundary.end():].strip()
        # Avoid scanning every possible list separator when the following
        # text does not even begin with a recognized browse category.
        if not _POSITIVE_CATEGORY_BROWSE.match(suffix):
            continue
        prior = _CONTRAST.split(subject[:boundary.start()])[-1]
        medical = bool(_MEDICAL_SCOPE.search(prior))
        if not (medical or _EXPLICIT_AVOIDANCE_HEAD.search(prior)):
            continue
        # A subsequent explicit restriction remains in the source and is
        # parsed normally; a bare ingredient or other unconsumed residue
        # cannot make the category qualify as an independent positive read.
        clause = _CONTRAST.split(suffix, maxsplit=1)[0].strip(" ,.;!?")
        clause = _NEW_RESTRICTION_TAIL.split(clause, maxsplit=1)[0].strip()
        read = _positive_category_clause(clause)
        if not read:
            # A comma-delimited explicit medical statement after a complete
            # price- or verb-marked browse is independent too. Leave the
            # actual statement in the source, including unknown ingredients.
            for comma in re.finditer(",", clause):
                candidate = _positive_category_clause(clause[:comma.start()].strip())
                if (
                    candidate and (candidate["price"] or candidate["verb"])
                    and _SCOPE_CUE.search(clause[comma.end():])
                ):
                    read = candidate
                    break
        if not read or not any(read[name] for name in ("quantifier", "price", "verb")):
            # "No peanuts, Chinese food" is not a distinct positive request;
            # a bare noun can still be an ingredient/category avoidance.
            continue
        if medical and not (
            boundary.group() == "," and read["quantifier"] and (read["price"] or read["verb"])
        ):
            # A medical declaration can name a whole cuisine. Only a
            # comma-separated, positively quantified and price/verb-marked
            # new read is independent; never split a medical conjunction.
            continue
        if boundary.group() != "," and not (
            read["verb"] or (read["price"] and (read["quantifier"] or read["noun"]))
        ):
            # "no peanuts and Chinese dishes" is still an ambiguous list.
            continue
        boundaries.append(boundary.span())
    for start, end in reversed(boundaries):
        subject = subject[:start] + "; " + subject[end:]
    return subject


_QUESTION = re.compile(
    r"^(?:(?:please|can you)\s+)?(?:does|do(?!\s+not)|is|are|has|have|what|which|can (?:it|this|that|i))\b"
    r".*\b(?:contain\w*|ingredient\w*|allerg\w*|safe)\b"
    r"|^does\b.*\b(?:have|include)\b.*\b(?:dairy|milk|peanuts?|nuts?|eggs?|gluten|soy|shellfish)\b"
    r"|^(?:is|are)\s+(?:it|this|that|these|those)\b.*\b(?:vegan|vegetarian)\b"
    r"|^what\s+(?:does\s+)?(?:vegan|vegetarian|celiac|allerg\w*)\b"
    r"|^(?:show|list|tell me|check)\b.{0,75}\b(?:allergens?|allergies|ingredients?)\b"
    rf"|^kya\s+.*(?:\b{_ROMAN_SYMPTOM}\b|\b(?:parhez|parheiz|allergy)\b)"
    rf"|^(?:does|do|is|are|(?:has|have)\s+(?:i|we|you|they|he|she)|what|which|can|could|should|will|would|might)\b.*\b(?:{_REACTION_QUALIFIED}|{_REACT_ADVERSE}|hives|rash|itching|swelling|anaphylaxis)\b"
)
_NEGATIVE_CONTAINMENT = re.compile(
    r"\b(?:(?:which|that)\s+)?(?:does(?:n't|\s+not)|do(?:n't|\s+not)|must\s+not|should\s+not)\s+"
    r"(?:contain|include|have|use)\s+"
)
_CONTAINMENT_BROWSE = re.compile(
    r"^(?:(?:please|could you|can you|would you)\s+)*(?:show|find|list|suggest|recommend|bring me)\b"
    r"|^(?:which|what)\s+(?:food|foods|dishes?|desserts?|options?|items?|meals?)\b"
    r"|^can\s+i\s+(?:get|have|find)\b"
)
_REPORT = re.compile(r"\b(?:said|says|told me|wrote|quote(?:d)?|example|imagine|hypothetical|suppose|what if)\b")
_HYPOTHETICAL = re.compile(r"^(?:if|suppose|imagine|what if|agar|yadi)\b")
_THIRD_PARTY = re.compile(
    r"\b(?:my|our)\s+(?:friend|colleague|coworker|partner|sibling|mother|father|child|son|daughter|guest|wife|husband|roommate)\b"
    r"|^(?:they|he|she)\b|\b(?:someone|another diner|a friend)\s+(?:who\s+)?(?:is|has)\b"
    r"|\b(?:mere|meri|hamare|hamari)\s+(?:dost|beta|beti|bachcha|bachchi|maa|pita|pati|patni)\b"
)
_NOT_EATING = re.compile(r"\b(?:not|won't|will not|isn't|aren't)\s+(?:be\s+)?(?:eating|eat|sharing|share|joining|join)\b")
_PERSONAL_DIET = re.compile(
    r"\b(?:i am|i'm|we are|we're|main|hum|i eat only|we eat only|i need only|i only eat)\s+"
    r"(?:(?:a|an|strict|strictly|pure|only)\s+)*(jain|veg(?:etarian)?|eggetarian|shakahari)\b"
)
_DIET_RANK = ["jain", "veg", "eggetarian", "nonveg"]
# Catalogue does not verify these medical or compositional claims. Do not
# translate them into a different, supposedly equivalent allergen.
_UNSUPPORTED = {
    "vegan": r"\b(?:vegan|plant[- ]based)\b",
    "celiac disease": r"\b(?:celiac|coeliac)\b",
    "lactose intolerance": r"\b(?:lactose\s+intoleran\w*|intoleran\w*\s+(?:of|to)\s+lactose)\b",
    "ingredient intolerance": r"\bintoleran\w*\b",
    "medical diet": r"\b(?:diabet(?:es|ic)|low\s+sodium|renal diet|kosher|halal)\b",
}


@dataclass
class FoodDeclaration:
    allergens: set[str] = field(default_factory=set)
    unknown: set[str] = field(default_factory=set)
    diet: str | None = None
    browse_diet: str | None = None
    clarify: str = ""


def normalized_subject(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return _ALIAS_PATTERN.sub(lambda match: _ALIASES[match.group()], text)


def _declaration_clauses(subject, quoted_scope):
    """Keep explicit first-person scope over an elided contrast predicate.

    "I have no reaction to dairy but have a serious reaction to peanuts"
    contains two claims. The second inherits only the current speaker, not
    the previous polarity or food. Never inherit across a sentence boundary,
    reported/hypothetical speech, or another explicit diner.
    """
    start, preceding, speaker = 0, "", None
    boundaries = [*_CONTRAST.finditer(subject), None]
    for boundary in boundaries:
        end = boundary.start() if boundary else len(subject)
        clause = subject[start:end].strip(" ,")
        elided = re.match(
            rf"^(?:have|has|get|gets|experience|experiences)\s+(?:an?\s+)?"
            rf"(?:{_REACTION_QUALIFIED}|hives|rash|itching|swelling)\b"
            rf"|^{_REACT_ADVERSE}\b",
            clause,
        )
        if preceding in ("but", "however") and elided:
            if speaker and re.match(r"^(?:have|get|experience|react)\b", clause):
                clause = speaker + " " + clause
            else:
                # A linked predicate without an asserted current eater
                # cannot become a free-standing declaration. In particular
                # this covers negated hypothetical, question or non-diner
                # first clauses. A later explicitly stated "but I ..." is
                # independent and is still examined.
                clause = ""
        explicit = re.match(r"^(i|we)\b", clause)
        speaker = (
            explicit[1] if explicit and not quoted_scope and not _REPORT.search(clause)
            and not _THIRD_PARTY.search(clause) and not _HYPOTHETICAL.match(clause)
            else None
        )
        yield clause
        if boundary:
            preceding = boundary.group().strip()
            start = boundary.end()


def declarations(subject, legacy_extract):
    subject = normalized_subject(subject)
    output = FoodDeclaration()
    # Reported or hypothetical speech is not evidence of the customer's own
    # allergy. Remove the quoted span, and require clarification when its
    # scope may matter; never let a quoted food phrase trigger an edit.
    quoted_scope = bool(_REPORT.search(subject) and (
        _SCOPE_CUE.search(subject) or _RESTRICTION_REF.search(subject)
    ))
    if quoted_scope:
        output.clarify = "Is that restriction for someone eating this order? Please confirm the ingredient or diet before choosing."
        if not (
            _NOT_EATING.search(subject)
            or _HYPOTHETICAL.match(subject)
            or re.match(r"^(?:for example|as an example|hypothetically)\b", subject)
        ):
            output.unknown.add("diner restriction scope")
        subject = re.sub(r'“[^”]*”|"[^"]*"|(?<!\w)\'[^\']*\'(?!\w)', " ", subject)
    # Mask cart negation before generic postfix ingredient avoidance rewrites
    # turn "hata mat do" into "no hata". Only exact standalone segments qualify.
    subject = _without_cart_opt_out(subject)
    subject = _without_conversation_refusal(subject)
    subject = _separate_positive_category_browse(subject)
    # Preserve the existing explicit exception grammar before splitting on
    # contrast conjunctions (e.g. "no allergies but cashews").
    subject = re.sub(
        r"\b(?:no|without|(?:do\s+not|don't)\s+have)\s+"
        r"(?:(?:any|known|food|dietary|specific|other)\s+)*(?:allerg(?:y|ies)|restrictions?)\b"
        r"\s*,?\s*(?:except(?:\s+for)?|other\s+than|apart\s+from|besides|but(?:\s+for)?)\s+"
        r"(?!(?:i|we|you|please|order|add|get|show|find|want|would|can)\b)",
        "allergic to ", subject,
    )
    # "Not allergic to dairy, only to peanuts" contains an affirmative
    # exception, not two denied allergens. Keep the two scopes distinct.
    subject = re.sub(
        r"(\b(?:not|never|no longer)\s+(?:actually\s+)?allergic\s+to\s+[^,;.!?]+?)"
        r"(?:,|\band\b|\bbut\b)\s+(?:only|just)\s+(?:to\s+)?",
        r"\1; allergic to ", subject,
    )
    subject = re.sub(
        r"\b(?:i|we)\s+(?:can\s+)?(?:eat|have)\s+(?:everything|anything)\s+(?:except(?:\s+for)?|but)\s+",
        "without ", subject,
    )
    scoped_statement = False
    preceding_denial = False
    for clause in _declaration_clauses(subject, quoted_scope):
        if not clause:
            continue
        if _DENIED.search(clause):
            preceding_denial = True
            output.clarify = output.clarify or (
                "I won’t remove existing food restrictions from this statement. "
                "Please confirm what you want to browse or add in a separate request."
            )
            continue
        if preceding_denial and re.fullmatch(
            r"(?:(?:only|just|to)\s+)*(?:peanuts?|dairy|milk|eggs?|gluten|soy|shellfish|sesame|nuts?|cashews?)"
            r"(?:\s*(?:,|and|or|aur)\s*(?:peanuts?|dairy|milk|eggs?|gluten|soy|shellfish|sesame|nuts?|cashews?))*",
            clause,
        ):
            # A bare ingredient after a denied allergy is credible but
            # ambiguous. Fail closed rather than treating it as permitted.
            output.unknown.add("allergy details")
            preceding_denial = False
            continue
        preceding_denial = False
        if _HYPOTHETICAL.match(clause) and (_SCOPE_CUE.search(clause) or _RESTRICTION_REF.search(clause)):
            output.clarify = output.clarify or "Is that restriction for your current order?"
            continue
        if _QUESTION.match(clause) and not (
            _CONTAINMENT_BROWSE.match(clause) and _NEGATIVE_CONTAINMENT.search(clause)
        ) and not re.search(
            r"\b(?:without|free\b|avoid|exclude|no\s+(?:peanuts?|nuts?|dairy|milk|gluten|eggs?|soy|shellfish))",
            clause,
        ):
            output.clarify = output.clarify or (
                "Which dish do you mean? I can show its listed allergens, but cannot guarantee ingredients."
            )
            # A question asking for safety with an explicit first-person
            # allergy later in the clause is unresolved, not safe to ignore.
            if re.search(r"\b(?:i am|i'm|i have|we have|mujhe)\b.*\b(?:allerg\w*|intoleran\w*)\b", clause):
                output.unknown.add("allergy details")
            continue
        if (
            (_THIRD_PARTY.search(clause) or (quoted_scope and _REPORT.search(clause)))
            and (_SCOPE_CUE.search(clause) or _RESTRICTION_REF.search(clause))
        ):
            output.clarify = output.clarify or "Is that restriction for someone eating this order?"
            if not _NOT_EATING.search(subject):
                output.unknown.add("diner restriction scope")
            continue
        if quoted_scope and _REPORT.search(clause):
            continue
        # Explicit permissions are not exclusions, and do not truncate
        # a subsequent restrictive clause in the same message.
        clause = re.sub(
            r"^(?:(?:i|we)\s+can\s+(?:eat|have|tolerate)\s+(?:dairy|milk|peanuts?|nuts?|eggs?|gluten|soy|shellfish)"
            r"|(?:dairy|milk|peanuts?|nuts?|eggs?|gluten|soy|shellfish)\s+(?:(?:is|are)\s+)?(?:fine|ok(?:ay)?|allowed|safe|chalega))"
            r"(?=\s*(?:$|,|\band\b|\baur\b))", " ", clause,
        )
        clause = re.sub(
            r"^not\s+(?=(?:dairy|milk|peanuts?|nuts?|eggs?|gluten|soy|shellfish|sesame|cashews?)\b)",
            "without ", clause,
        )
        clause = re.sub(
            r"\b(?:i|we)\s+can\s+(?:eat|have)\s+(?:everything|anything)\s+except\s+",
            "without ", clause,
        )
        # Explicit plural declaration and punctuation forms share the
        # same coordinated ingredient-list grammar.
        clause = re.sub(
            r"\b(?:my|our)\s+allergies\s+(?:are|include)\b|\ballergies\s+to\b|\ballergy\s*:",
            "allergic to ", clause,
        )
        # Romanized and normalized Hindi ingredient-lists have a postfix
        # avoidance cue. Never classify the ingredient name alone as an allergy.
        clause = re.sub(
            r"\b(?:mujhe\s+)?(.+?)\s+se\s+(?:bhi\s+)?allerg(?:y|ic)\s+(?:hai|hain|h)$",
            r"allergic to \1", clause,
        )
        clause = re.sub(r"\bbina\s+(.+?)\s+ke\b", r"without \1", clause)
        # Explicit negative serving/containment requests are real food
        # exclusions, not generic negated order actions or ingredient
        # questions (the inquiry and hypothetical guards already ran).
        # A dish/category target is distinguished below; unknown ingredient
        # names, including Unicode names, still fail closed.
        clause = re.sub(
            r"\b(?:do\s+not|don't|must\s+not|mustn't|should\s+not|shouldn't|never)\s+"
            r"(?:give|serve|bring)\s+(?:(?:me|us)\s+)?(?:(?:any|some)\s+)?"
            r"(?:(?:anything|food|foods|dishes?|items?|something)\s+(?:with|containing|made\s+with)\s+)?",
            "no ", clause,
        )
        clause = re.sub(_INGREDIENT_ADD_EXCLUSION, "without ", clause)
        if _CONTAINMENT_BROWSE.match(clause) or re.search(
            r"\b(?:which|that)\s+(?:does(?:n't|\s+not)|do(?:n't|\s+not)|must\s+not|should\s+not)\s+"
            r"(?:contain|include|have|use)\b", clause,
        ):
            clause = _NEGATIVE_CONTAINMENT.sub("without ", clause)
        clause = re.sub(
            rf"(?<![{_WORD}])(?P<name>[^\W\d_][{_WORD}-]*"
            rf"(?:\s+(?:aur|or|and)\s+[^\W\d_][{_WORD}-]*)*)"
            r"\s+(?:mat|nahi|nahin)\s+(?:dalna|daalna|dalo|daliye|dena|do|dijiye|rakhna)\b",
            r"no \g<name>", clause,
        )
        clause = re.sub(
            r"\b(?:i\s+)?(?:don't|do not|cannot|can't)\s+want\s+(?:anything|food|something|dishes?)\s+(?:with|containing)\s+(.+?)(?:\s+in it)?$",
            r"without \1", clause,
        )
        clause = re.sub(
            r"\b(?:main\s+)?(.+?)\s+(?:bilkul\s+)?nahi\s+(?:kha(?:ta|ti)?|kha sakta|kha sakti)\b",
            r"without \1", clause,
        )
        # Explicit refusal of a named ingredient is a restriction rather
        # than a generic negated cart action ("don't want dosa").
        clause = re.sub(
            r"\b(?:i\s+)?(?:don't|do not|cannot|can't)\s+want\s+(?:any\s+)?"
            r"(?=(?:peanuts?|dairy|milk|eggs?|gluten|soy|shellfish|sesame|nuts?|tree nuts?|cashews?|almonds?|onion|garlic)\b)",
            "without ", clause,
        )
        # Explicit Hindi/Hinglish food-reaction or avoidance statements.
        # These grammars are anchored to the current diner (or an unqualified
        # ingredient avoidance), not a free-floating symptom keyword.
        if (roman := _ROMAN_ADVERSE.fullmatch(clause)) or (roman := _ROMAN_AVOID.fullmatch(clause)):
            food = roman["food"].strip()
            if _NON_FOOD_REACTION_TARGET.fullmatch(food):
                continue
            clause = "without " + food
        # A described reaction is not a medical diagnosis. It is an
        # unambiguous request to avoid its named food; otherwise hold while
        # the person clarifies the ingredient/reaction.
        reaction = re.search(
            rf"\b(?:hives|anaphylaxis|(?:an?\s+)?{_REACTION_QUALIFIED}|{_REACT_ADVERSE}|throat\s+(?:swells?|closes?|swelling)|"
            r"rash|itching|swelling|makes? me sick|gets?\s+sick|got\s+sick|"
            r"difficulty breathing|can't breathe|cannot breathe)\b", clause
        )
        if reaction:
            severe_reaction = re.search(
                r"\b(?:anaphylaxis|(?:severe|serious)\s+reactions?|react\s+severely|throat\s+(?:swells?|closes?|swelling)|difficulty breathing|can't breathe|cannot breathe)\b",
                clause,
            )
            direct_reaction = re.search(
                r"^(.{1,80}?)\s+(?:give|gives|cause|causes|trigger|triggers|make|makes)\s+(?:me|us)\s+"
                rf"(?:hives|anaphylaxis|(?:an?\s+)?{_REACTION_QUALIFIED}|rash|itching|swelling|sick)\b",
                clause,
            ) or re.search(
                rf"\b(?:i|we)\s+(?:get|have|experience)\s+(?:hives|(?:an?\s+)?{_REACTION_QUALIFIED}|(?:a\s+)?rash|itching|swelling)\s+(?:from|to|after eating)\s+(.+)",
                clause,
            ) or re.search(
                r"^(.{1,80}?)\s+(?:make|makes|cause|causes)\s+(?:my|our)\s+throat\s+(?:swell|close)\b",
                clause,
            ) or re.search(
                r"\b(?:i|we)\s+(?:get|got)\s+sick\s+(?:when\s+(?:i|we)\s+eat|after eating|from)\s+(.+)",
                clause,
            )
            direct_reaction = direct_reaction or re.search(
                rf"\b(?:i|we)\s+{_REACT_ADVERSE}\s+(?:to|from|after eating)\s+(.+)",
                clause,
            )
            if direct_reaction and _NON_FOOD_REACTION_TARGET.fullmatch(direct_reaction[1].strip()):
                continue
            if direct_reaction and not _THIRD_PARTY.search(clause):
                clause = "without " + direct_reaction[1]
            elif not _HYPOTHETICAL.match(clause):
                output.unknown.add("food reaction details")
            if severe_reaction:
                # Ingredient filter alone cannot establish that a food is
                # safe in the face of a serious described reaction.
                output.unknown.add("food reaction details")
        if re.search(r"\b(?:sesame|cashews?|almonds?|onion|garlic)\s+(?:bilkul\s+)?(?:nahi|nahin)\b", clause):
            clause = re.sub(r"\b(sesame|cashews?|almonds?|onion|garlic)\s+(?:bilkul\s+)?(?:nahi|nahin)\b", r"without \1", clause)
        unsupported = {name for name, pattern in _UNSUPPORTED.items() if re.search(pattern, clause)}
        if _SCOPE_CUE.search(clause) and re.search(
            r"\b(?:not sure|unsure|might be|maybe|may be|possibly|suspect|think i am|think i'm)\b",
            clause,
        ):
            unsupported.add("food restriction details")
        if "lactose intolerance" in unsupported:
            unsupported.discard("ingredient intolerance")
        # A named supported ingredient can be directly excluded regardless
        # of why the person avoids it (e.g. "intolerant to dairy"). Do not
        # equate a distinct medical condition such as lactose intolerance
        # with dairy, or claim medical verification from a catalogue label.
        known, unknown = legacy_extract(_without_non_food_scope(clause))
        if "ingredient intolerance" in unsupported and known and not unknown:
            unsupported.discard("ingredient intolerance")
        # A credible affirmative declaration with an empty/unparseable
        # subject must never fall through to a usable quote. This also
        # guards future scripts/lexical variants that the name extractor
        # cannot tokenize. Generic absence is explicitly NOT a retraction.
        absent = re.search(
            r"\b(?:no|without|(?:don't|do not)\s+have)\s+"
            r"(?:(?:any|known|food|dietary|specific|other)\s+)*(?:allerg(?:y|ies)|restrictions?)\b",
            clause,
        )
        if not known and not unknown and not unsupported and not absent:
            if re.search(
                r"\b(?:i am|i'm|we are|we're|i have|we have|i suffer from|we suffer from|mujhe|mere)\b"
                r".{0,100}\ballerg(?:y|ic|ies)\b",
                clause,
            ) or re.match(r"^(?:allergic(?:\s+to)?|allerg(?:y|ies)\s+to)\b", clause):
                unknown = ["allergy details"]
            elif re.search(
                r"\b(?:cannot|can't|shouldn't|should not|mustn't|must not)\s+(?:eat|have|consume|tolerate)\b"
                r"|\b(?:stay away from|steer clear of)\b",
                clause,
            ):
                unknown = ["food restriction details"]
        output.allergens.update(known)
        output.unknown.update(unknown)
        output.unknown.update(unsupported)
        diet = _PERSONAL_DIET.search(clause)
        if diet:
            value = "veg" if diet[1] in {"veg", "vegetarian", "shakahari"} else diet[1]
            output.diet = min(output.diet or "nonveg", value, key=_DIET_RANK.index)
        # Only scoped affirmative user wording can add a browse diet;
        # a model guess or a negative/third-party statement cannot do so.
        for value, pattern in (
            ("jain", r"\bjain\b"), ("veg", r"\b(?:veg|vegetarian|shakahari)\b"),
            ("eggetarian", r"\beggetarian\b"), ("nonveg", r"\bnon[ -]?veg(?:etarian)?\b"),
        ):
            if re.search(pattern, clause) and not (
                value == "veg" and re.search(r"\bnon[ -]?veg(?:etarian)?\b", clause)
            ):
                output.browse_diet = min(output.browse_diet or "nonveg", value, key=_DIET_RANK.index)
        if known or unknown or unsupported or diet:
            scoped_statement |= bool(_SCOPE_CUE.search(clause) or re.search(r"\b(?:i|we|mujhe|main)\b", clause))
    # Explicit identity/restriction statements mixed with an add/edit command
    # get persisted first, then the user can make a separate exact selection.
    # A clear broad selection delegation is a positive control: the user
    # can ask Genie to choose something spicy/veg under a cap, and the
    # authoritative checkout restrictions will still apply to that choice.
    # Do not extend this exception to a named target, mixed cart commands
    # or reported/ambiguous scopes.
    delegated = bool(
        re.match(
            r"^(?:please\s+)?order\s+(?:something|anything)\s+(?:spicy|mild|vegetarian|veg|jain|eggetarian|sweet|healthy)\b",
            subject,
        )
        and not re.search(r"\b(?:d\d{4}|like|called|named|exact|from|instead)\b", subject)
        and not output.clarify and not output.unknown
    )
    if (scoped_statement or output.allergens or output.diet) and (
        re.search(r"\b(?:add|swap|replace|buy|checkout|confirm|double it|set quantity|remove)\b", subject)
        or (
            not delegated and scoped_statement
            and re.search(r"(?:^|[.;!?]\s*|\b(?:then|please)\s+)order\s+(?!$)", subject)
        )
    ):
        output.clarify = output.clarify or (
            "I’ve recorded the food restrictions. Please confirm the exact dish or cart change in a separate request."
        )
    output.allergens = set(normalize(output.allergens))
    return output


def correction_target(text):
    """Return a label for an explicit retraction, never a generic denial."""
    subject = normalized_subject(text).strip(" .!?")
    label = r"([^\W\d_][\w \u0900-\u097f-]{0,60})"
    match = re.fullmatch(
        r"(?:actually,?\s+)?" + label + r"\s+(?:was|were)\s+(?:entered|added|stated)\s+in\s+error", subject
    ) or re.fullmatch(r"clear unverified restriction\s*:\s*" + label, subject)
    return match[1].strip() if match else None
