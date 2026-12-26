"""Conservative, user-text-only food declaration interpretation.

An avoidance claim is not a positive order action. Unsupported declarations
stay unresolved; only explicit, scoped corrections can retract those holds.
The catalogue cannot establish medical suitability or cross-contamination.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from .catalog import normalize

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
}
_WORD = r"\w\u0900-\u097f"
_ALIAS_PATTERN = re.compile(
    rf"(?<![{_WORD}])(?:"
    + "|".join(map(re.escape, sorted(_ALIASES, key=len, reverse=True)))
    + rf")(?![{_WORD}])"
)
_SCOPE_CUE = re.compile(r"\b(?:allerg\w*|intoleran\w*|celiac|coeliac|vegan|vegetarian|eggetarian|jain|hives|anaphylaxis|rash|swelling|throat\s+swells?|gets?\s+sick|got\s+sick|makes?\s+me\s+sick|difficulty breathing|can't breathe)\b")
_RESTRICTION_REF = re.compile(
    r"\b(?:no|without|avoid|exclude)\s+(?:any\s+)?(?:peanuts?|dairy|milk|nuts?|eggs?|gluten|soy|shellfish|sesame|cashews?)\b"
    r"|\b(?:cannot|can't|don't|do not|shouldn't|should not|mustn't|must not)\s+(?:eat|have|consume|tolerate)\b"
    r"|\bstay\s+away\s+from\b"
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
)
_CONTRAST = re.compile(
    r"[.;!?]+|\b(?:but|however|lekin|magar)\b|"
    r"(?:,|\b(?:and|aur)\b)\s*(?=(?:i|we|they|he|she|my|our|please|then|actually)\b)"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=(?:peanuts?|dairy|milk|eggs?|gluten|soy|shellfish|sesame|nuts?|cashews?)\s+(?:(?:is|are)\s+)?(?:fine|ok(?:ay)?|allowed|safe|chalega)\b)"
    r"|(?:,|\b(?:and|aur)\b)\s*(?=(?:actually\s+)?(?:allerg(?:y|ic)\s+to|no\b|without\b|avoid\b|exclude\b))"
    r"|(?<=hai)\s+aur\s+(?=[^.?!;]*\bse\s+(?:bhi\s+)?allergy\b)"
)
_QUESTION = re.compile(
    r"^(?:(?:please|can you)\s+)?(?:does|do(?!\s+not)|is|are|has|have|what|which|can (?:it|this|that|i))\b"
    r".*\b(?:contain\w*|ingredient\w*|allerg\w*|safe)\b"
    r"|^does\b.*\b(?:have|include)\b.*\b(?:dairy|milk|peanuts?|nuts?|eggs?|gluten|soy|shellfish)\b"
    r"|^(?:is|are)\s+(?:it|this|that|these|those)\b.*\b(?:vegan|vegetarian)\b"
    r"|^what\s+(?:does\s+)?(?:vegan|vegetarian|celiac|allerg\w*)\b"
    r"|^(?:show|list|tell me|check)\b.{0,75}\b(?:allergens?|allergies|ingredients?)\b"
)
_REPORT = re.compile(r"\b(?:said|says|told me|wrote|quote(?:d)?|example|imagine|hypothetical|suppose|what if)\b")
_HYPOTHETICAL = re.compile(r"^(?:if|suppose|imagine|what if)\b")
_THIRD_PARTY = re.compile(
    r"\b(?:my|our)\s+(?:friend|colleague|coworker|partner|sibling|mother|father|child|son|daughter|guest|wife|husband|roommate)\b"
    r"|^(?:they|he|she)\b|\b(?:someone|another diner|a friend)\s+(?:who\s+)?(?:is|has)\b"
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
    for clause in _CONTRAST.split(subject):
        clause = clause.strip(" ,")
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
        if _QUESTION.match(clause) and not re.search(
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
        clause = re.sub(
            r"\b(peanuts?|dairy|milk|egg|gluten|soy|shellfish|sesame|cashews?)\s+(?:mat|nahi|nahin)\s+(?:dalna|daalna|dena)\b",
            r"without \1", clause,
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
        # A described reaction is not a medical diagnosis. It is an
        # unambiguous request to avoid its named food; otherwise hold while
        # the person clarifies the ingredient/reaction.
        reaction = re.search(
            r"\b(?:hives|anaphylaxis|(?:an?\s+)?allergic reaction|throat\s+(?:swells?|closes?|swelling)|"
            r"rash|itching|swelling|makes? me sick|gets?\s+sick|got\s+sick|"
            r"difficulty breathing|can't breathe|cannot breathe)\b", clause
        )
        if reaction:
            severe_reaction = re.search(
                r"\b(?:anaphylaxis|throat\s+(?:swells?|closes?|swelling)|difficulty breathing|can't breathe|cannot breathe)\b",
                clause,
            )
            direct_reaction = re.search(
                r"^(.{1,80}?)\s+(?:give|gives|cause|causes|trigger|triggers|make|makes)\s+(?:me|us)\s+"
                r"(?:hives|anaphylaxis|(?:an?\s+)?allergic reaction|rash|itching|swelling|sick)\b",
                clause,
            ) or re.search(
                r"\b(?:i|we)\s+(?:get|have|experience)\s+(?:hives|(?:an?\s+)?allergic reaction|(?:a\s+)?rash|itching|swelling)\s+(?:from|to|after eating)\s+(.+)",
                clause,
            ) or re.search(
                r"^(.{1,80}?)\s+(?:make|makes|cause|causes)\s+(?:my|our)\s+throat\s+(?:swell|close)\b",
                clause,
            ) or re.search(
                r"\b(?:i|we)\s+(?:get|got)\s+sick\s+(?:when\s+(?:i|we)\s+eat|after eating|from)\s+(.+)",
                clause,
            )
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
        known, unknown = legacy_extract(clause)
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
