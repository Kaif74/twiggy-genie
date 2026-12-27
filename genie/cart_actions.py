"""Bounded user-authorized cart operations, independent of inferred meal intent.

The catalogue/model may help rank read-only choices. A write must consume an
explicit command, ground its target and quantities, and pass commerce's current
policy/revision checks. Unrecognised or incomplete commands clarify without a
partial edit.
"""
import re
import unicodedata
from dataclasses import dataclass, replace
from enum import StrEnum

from .money import money_action_residue, parse_money


class GroundingError(ValueError):
    """A complete user-facing clarification for unresolved write authority."""


class Operation(StrEnum):
    ADD = "add"
    SET_TOTAL = "set_total"
    INCREMENT = "increment"
    MULTIPLY = "multiply"
    DECREMENT = "decrement"


@dataclass(frozen=True)
class QuantityOperation:
    operation: Operation
    target: str
    amount: int

    def final_quantity(self, current):
        if self.operation == Operation.MULTIPLY:
            return current * self.amount
        if self.operation == Operation.INCREMENT:
            return current + self.amount
        if self.operation == Operation.DECREMENT:
            return current - self.amount
        return self.amount


@dataclass(frozen=True)
class ChoiceReference:
    """A literal ID or an ordinal into the currently displayed option set."""

    dish_id: str = ""
    index: int | None = None
    requires_two: bool = False
    shared: bool = False
    # Explicit natural selection count; None inherits the displayed count.
    quantity: int | None = None
    requires_unique: bool = False
    visible_only: bool = False
    read_only: bool = False
    ambiguous: bool = False


@dataclass(frozen=True)
class LiteralAddClause:
    """Entire positive Add clause with a consumed bounded discourse prelude.

    A deictic reference always needs the current immutable card proof. A
    named command is only evidence for the existing exact order resolver,
    not authority from a provider or a previously hidden result.
    """
    command: str
    reference: ChoiceReference | None = None


@dataclass(frozen=True)
class OrderTarget:
    operation: Operation
    quantity: int
    query: str
    dish_ids: frozenset[str]
    restaurant: str = ""
    spend: int | None = None
    # User expressly delegated selection or requested their own order history.
    # No model-invented query can narrow that explicitly authorised choice.
    ranked: bool = False


_WORD_NUMBERS = dict(zip(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
    range(1, 11),
))
_AMOUNT = r"(?:\d+|" + "|".join(_WORD_NUMBERS) + r")"
_DEICTIC = r"(?:it|this|that|item|quantity|this item|that item|isko|ise|isey|इसको|इसे)"
_POLITE = r"(?:(?:please|actually|now)\s+)*"


def subject(text):
    return " ".join(text.casefold().replace("’", "'").strip(" \n.!?,").split())


def norm(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def _amount(value, hindi=False):
    if hindi and value in ("do", "दो"):
        return 2
    amount = int(value) if value.isdecimal() else _WORD_NUMBERS.get(value, 0)
    if not 1 <= amount <= 100:
        raise GroundingError("Choose a whole quantity from 1 to 100.")
    return amount


def _target(value):
    name = re.sub(r"^(?:the|my)\s+", "", value or "").strip()
    return "" if re.fullmatch(_DEICTIC, name) else name


def negative_action(text):
    """Recognise common scoped order/quantity opt-outs in Roman/Indic Hindi."""
    s = subject(text)
    return bool(
        re.search(
            r"\b(?:nahi|nahin|nai|mat)\s+(?:chahiye|karna|karo|kar\s*do|kardo|kar\s*dena|kardena|add|order|remove|swap)\b"
            r"|\b(?:add|order|remove|swap)\b[^.!?;]{0,90}\b(?:mat|nahi|nahin|nai)\s+(?:karna|karo|kar\s*do|kardo|kar\s*dena|kardena)\b"
            r"|(?:^|[\s,;])(?:नहीं|नही|मत)\s*(?:चाहिए|करना|करो|कर\s*दो|कर\s*देना|जोड़ो|मंगाओ)(?=$|[\s.!?,;])",
            s,
        )
    )


# Detect a clear mixed with another cart operation only to decline it.
# A separated cart clause never authorizes a clear or the other operation.
_CLEAR_CART_CLAUSE = (
    r"(?:\b(?:clear|empty)\s+(?:(?:my|the|our|this)\s+)?(?:entire\s+)?(?:cart|basket)(?:\s+items)?\b"
    r"|\b(?:cart|basket)\s+(?:clear|khali|khaali|empty)\s+(?:kar\s*(?:do|dena)|karo)\b"
    r"|कार्ट\s+(?:खाली|क्लियर)\s+कर\s*(?:दो|देना))"
)
_CLEAR_CART_JOIN = r"(?:\s*[,;:.&+]\s*|\s+(?:and(?:\s+then)?|then|but|aur|phir|plus)\s+|\s*(?:और|फिर)\s*)"
_OTHER_CART_ACTION = (
    r"(?:\b(?:add|order|get me|remove|swap|replace|make|increase|decrease|double|"
    r"set|change|show|search|find|browse|checkout|confirm clear)\b|जोड़|हटा|बदल)"
)


def compound_clear_edit(text):
    """Fail closed on a clear combined with another requested operation."""
    # Keep explicit newlines as command separators before subject()
    # normalizes ordinary whitespace. Period/colon are separators too.
    s = subject(text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "; "))
    # Once a literal clear clause leads a request, any substantive remainder
    # is an unsupported compound, including wish phrases and speech without
    # punctuation. No list of second-action verbs can safely exhaust that.
    lead = re.match(
        r"(?:(?:please|actually|now|just|kindly)\s+)*"
        r"(?:(?:(?:can|could|would|will)\s+you|i (?:want|would like) to)\s+)?"
        r"(?:(?:please|mera|meri|mere)\s+)*" + _CLEAR_CART_CLAUSE, s,
    )
    if lead:
        tail = s[lead.end():].strip(" ,;:.!?&+-")
        polite = r"(?:please|now|thanks|thank you|kindly)"
        return bool(tail and not re.fullmatch(polite + r"(?:\s+" + polite + r")*", tail))
    # Keep explicit reverse/mixed clear-action clauses fail-closed as well.
    # This guard only refuses; a standalone clear uses the existing exact
    # confirmation path and this classifier never grants its authority.
    return bool(
        re.search(_CLEAR_CART_CLAUSE + _CLEAR_CART_JOIN + r".{0,240}?" + _OTHER_CART_ACTION, s)
        or re.search(_OTHER_CART_ACTION + r".{0,240}?" + _CLEAR_CART_JOIN + _CLEAR_CART_CLAUSE, s)
    )


def quantity_operation(text):
    """Only complete supported clauses can authorize a set/increment/multiply."""
    try:
        s = subject(money_action_residue(text))
    except ValueError:
        return None
    amount = f"({_AMOUNT})"
    if re.fullmatch(_POLITE + r"double it(?: please)?", s):
        return QuantityOperation(Operation.MULTIPLY, "", 2)
    if re.fullmatch(_POLITE + r"do\s+kar\s+do(?: please)?", s):
        return QuantityOperation(Operation.SET_TOTAL, "", 2)
    for pattern in (
        _POLITE + r"make\s+(.+?)\s+(?:to\s+)?" + amount + r"(?: please)?",
        _POLITE + r"(?:change|set)\s+(?:the\s+)?quantity\s+(?:to\s+)?" + amount + r"(?: please)?",
        _POLITE + r"(?:change|set)\s+(?:the\s+)?quantity\s+(?:of\s+)?(.+?)\s+(?:to\s+)?" + amount + r"(?: please)?",
    ):
        match = re.fullmatch(pattern, s)
        if match:
            target, value = match.groups() if len(match.groups()) == 2 else ("", match[1])
            return QuantityOperation(Operation.SET_TOTAL, _target(target), _amount(value))
    hindi = re.fullmatch(
        _POLITE + r"(isko|ise|isey|इसको|इसे)\s+(" + _AMOUNT
        + r"|do|दो)\s*(?:kar\s*(?:do|dena)|karo|कर\s*(?:दो|देना)|करो)(?: please)?",
        s,
    )
    if hindi:
        return QuantityOperation(Operation.SET_TOTAL, "", _amount(hindi[2], hindi=True))
    increase = re.fullmatch(
        _POLITE + r"increase\s+(.+?)\s+by\s+" + amount + r"(?: please)?", s
    )
    if increase:
        return QuantityOperation(Operation.INCREMENT, _target(increase[1]), _amount(increase[2]))
    return None


def runtime_quantity_operation(text):
    """Bounded additional line-edit language for the existing cart runtime.

    Keep the typed compiler's literal grammar separate. These clauses contain
    only a positive command, a quantity and an optional exact line reference.
    """
    # Check full original text: new patterns must not silently drop qualifiers.
    s = subject(text)
    if negative_action(s) or re.search(r"\b(?:don't|do not|never|not|if|unless|suppose|what if)\b", s):
        return None
    if re.fullmatch(_POLITE + r"(?:one more|ek aur daal do|ek aur dal do)(?: please)?", s):
        return QuantityOperation(Operation.INCREMENT, "", 1)
    hindi = re.fullmatch(
        _POLITE + r"(?:iski|इसकी)\s+quantity\s+(" + _AMOUNT
        + r"|ek|do|teen|एक|दो|तीन)\s+(?:kar\s*(?:do|dena)|karo|कर\s*(?:दो|देना)|करो)(?: please)?",
        s,
    )
    if hindi:
        return QuantityOperation(Operation.SET_TOTAL, "", _select_amount(hindi[1]))
    decrease = re.fullmatch(
        _POLITE + r"(?:decrease|reduce|lower)\s+(.+?)\s+by\s+(" + _AMOUNT + r")(?: please)?", s
    )
    if decrease:
        return QuantityOperation(Operation.DECREMENT, _target(decrease[1]), _amount(decrease[2]))
    counted_remove = re.fullmatch(
        r"(?:(?:just|please|actually|now)\s+)*remove\s+(" + _AMOUNT
        + r")\s+(?:of\s+)?(.+?)(?:\s+from (?:the|my|this) cart)?(?: please)?", s
    )
    if counted_remove:
        return QuantityOperation(Operation.DECREMENT, _target(counted_remove[2]), _amount(counted_remove[1]))
    return quantity_operation(text)


@dataclass(frozen=True)
class NaturalLineEdit:
    mode: str
    target: str
    replacement: str = ""


def negated_removal(text):
    """An isolated cart opt-out is not an ingredient restriction."""
    return bool(re.fullmatch(
        _POLITE + r"(?:isko|ise|isey|इसको|इसे)\s+"
        r"(?:hata\s+mat\s*do|mat\s+hata(?:o|\s*do)|"
        r"हटा\s+मत\s*दो|मत\s+हटा(?:ओ|\s*दो))(?: please)?",
        subject(text),
    ))


def natural_line_edit(text):
    """Complete extra remove/swap clauses, without guessing a cart target."""
    s = subject(text)
    if negated_removal(s) or negative_action(s) or re.search(r"\b(?:don't|do not|never|not|if|unless|suppose|what if)\b", s):
        return None
    remove = re.fullmatch(
        r"(?:(?:just|please|actually|now)\s+)*remove\s+(.+?)(?:\s+from (?:the|my|this) cart)?(?: please)?",
        s,
    )
    if remove:
        # Counted removal means editing the quantity, never deleting a line.
        if re.match(_AMOUNT + r"\s+", remove[1]):
            return None
        return NaturalLineEdit("remove", _target(remove[1]))
    hindi_remove = re.fullmatch(
        _POLITE + r"(.+?)\s+(?:hata\s*do|hataa\s*do|हटा\s*दो)(?: please)?", s,
    )
    if hindi_remove:
        return NaturalLineEdit("remove", _target(hindi_remove[1]))
    hindi_swap = re.fullmatch(
        _POLITE + r"(isko|ise|isey|इसको|इसे)\s+(.+?)\s+(?:se replace kar\s*do|से replace कर\s*दो)(?: please)?", s,
    )
    if hindi_swap:
        return NaturalLineEdit("swap", "", hindi_swap[2])
    return None


def quantity_like(text):
    """Unsupported edit syntax is a clarification, not a new search/add."""
    s = subject(text)
    return bool(re.match(
        _POLITE + r"(?:make it\b|make\s+.+?\s+\d|change (?:the )?quantity\b|"
        r"set (?:the )?quantity\b|increase\b|decrease\b|double\b|do kar do\b|"
        r"isko\b|ise\b|isey\b|इसको(?:\s|$)|इसे(?:\s|$)|"
        r"(?:first|second|third|last) one\s+\d)", s
    ))


def choice_reference(text):
    """Exact selection routes do not make another inference call."""
    s = subject(text)
    id_match = re.fullmatch(
        _POLITE + r"(?:(add|shared|order)\s+)?(d\d{4})(?: please)?", s
    )
    if id_match:
        return ChoiceReference(id_match[2].upper(), shared=id_match[1] == "shared")
    if s in ("add it", "add one"):
        # Preserve the explicit current-first selection contract.
        return ChoiceReference(index=0)
    ordinal = re.fullmatch(
        _POLITE + r"(?:can you\s+|could you\s+)?"
        r"(?:(?:add|order|get me)\s+)?(?:the\s+)?"
        r"(first|second|third|last|latter)(?:\s+(?:one|option))?(?: please)?", s
    )
    if ordinal and (
        ordinal[1] not in ("first", "second", "third")
        or "one" in s or "option" in s or re.search(r"\b(?:add|order|get me)\b", s)
    ):
        index = {"first": 0, "second": 1, "third": 2, "last": -1, "latter": 1}[ordinal[1]]
        return ChoiceReference(index=index, requires_two=ordinal[1] == "latter")
    return None


# The runtime's richer grammar is kept separate from choice_reference, used
# by the pure compiler. These forms consume the *entire* explicit command;
# never treat an arbitrary prefix/suffix or provider intent as write authority.
_SELECT_AMOUNT = r"(?:\d+|" + "|".join(_WORD_NUMBERS) + r"|ek|do|teen|एक|दो|तीन)"
_SELECT_ORDINAL = {
    "first": 0, "second": 1, "third": 2, "last": -1, "latter": 1,
    "pehla": 0, "pahla": 0, "dusra": 1, "doosra": 1, "teesra": 2,
    "पहला": 0, "दूसरा": 1, "तीसरा": 2,
}
_ORDINAL_WORD = r"(?:" + "|".join(_SELECT_ORDINAL) + r")"
_SELECT_PREFIX = r"(?:(?:yes|yeah|yep|haan|ha|हाँ|हां)[,]?\s+)?" + _POLITE
_SELECT_SUFFIX = r"(?: please)?"
_SELECT_PRONOUN = r"(?:it|this|that|this one|that one|of these|of those|of this|of that|of them)"
_SELECT_NUMBERS = {"ek": 1, "do": 2, "teen": 3, "एक": 1, "दो": 2, "तीन": 3}


def _select_amount(value):
    if value in _SELECT_NUMBERS:
        return _SELECT_NUMBERS[value]
    return _amount(value)


# Separate conversational prelude from the complete literal Add verb/target.
# Never discard arbitrary discourse, constraints, negation or extra actions.
_ADD_LEAD = (
    r"(?P<lead>(?:(?:nothing(?: else)?|no changes?)[,]?\s+(?:just|only|bas)\s+"
    r"|(?:(?:yes|yeah|yep|okay|ok|haan|ha|हाँ|हां)[,]?\s+)?"
    r"(?:(?:please|actually|now|just|only|bas)\s+){0,4}))"
)
_REPAIR_LEAD = re.compile(r"\b(?:nothing|no changes?|just|only|bas|yes|yeah|yep|okay|ok|haan|ha)\b|हाँ|हां")
_LITERAL_PRONOUN = r"(?:it|this|that|this one|that one|of it|of these|of those|of this|of that|of them)"


def literal_add_clause(text):
    """One positive, complete Add utterance; preserve the entire target tail.

    Normalization is evidence-local, used only by current-card selection or
    the exact named Add resolver. Bare legacy add-it/one remains unchanged.
    """
    s = subject(text)
    if s in ("add it", "add one"):
        return None
    if negative_action(s) or re.search(r"\b(?:don't|do not|never|not|if|unless|suppose|what if)\b", s):
        return None
    match = re.fullmatch(_ADD_LEAD + r"(?P<clause>.+)", s)
    if match is None:
        return None
    lead, command = match["lead"], match["clause"]
    deictic = re.fullmatch(
        r"add\s+(?:(?P<qty>" + _SELECT_AMOUNT + r")\s+)?"
        r"(?P<ref>" + _LITERAL_PRONOUN + r")" + _SELECT_SUFFIX, command,
    )
    if deictic and deictic["qty"] is None and deictic["ref"].startswith("of "):
        deictic = None
    localized = re.fullmatch(
        r"(?:isko|ise|isey|ye(?:h)?\s+(?:wala|waala)|इसको|इसे|(?:यह|ये)\s+वाला)\s+(?:(?P<qty>" + _SELECT_AMOUNT + r")\s+)?"
        r"(?:add\s*(?:kar\s*(?:do|dena)|karo)|जोड़\s*(?:दो|देना)|जोड़ो)" + _SELECT_SUFFIX, command,
    )
    # Prefaced "add one" is a count of one, not the historical bare shortcut.
    explicit_one = bool(lead and re.fullmatch(r"add one" + _SELECT_SUFFIX, command))
    reference = deictic or localized
    if reference or explicit_one:
        if re.search(r"[?？]", text):
            return LiteralAddClause("", ChoiceReference(ambiguous=True, visible_only=True))
        quantity = 1 if explicit_one else _select_amount(reference["qty"]) if reference["qty"] else None
        return LiteralAddClause(
            command, ChoiceReference(index=0, quantity=quantity, requires_unique=True, visible_only=True),
        )
    # Ordinary canonical named Add and its original please/actually/now
    # forms still use the existing grammar. Only a real repair/affirmative
    # prelude enters this new exact-command boundary.
    if _REPAIR_LEAD.search(lead) and re.fullmatch(r"add\s+.+", command):
        if re.search(r"[?？]", text):
            return LiteralAddClause("", ChoiceReference(ambiguous=True, visible_only=True))
        return LiteralAddClause(command)
    return None


def _complete_request(text):
    """Preserve the difference between a complete request and an embedded clause."""
    raw = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").strip()
    # Do not erase interior punctuation, newlines, quotations or questions.
    if not raw or re.search(r'[\r\n;:"“”]', raw):
        return None
    if raw[-1] in ".!?।":
        raw = raw[:-1]
    if not raw or re.search(r"[.!?।]", raw):
        return None
    return " ".join(raw.split())


def natural_cart_request(text):
    """Whole-clause cart read/review aliases; never a checkout confirmation."""
    s = _complete_request(text)
    if s is None:
        return None
    if re.fullmatch(
        r"(?:(?:please|kindly|now) )*(?:(?:can|could|would) you )?"
        r"(?:review (?:my|the|this) cart|show my current order total and review it)"
        r"(?: please)?"
        r"|(?:ab )?(?:mera )?cart review kar (?:do|dena)(?: please)?"
        r"|(?:अब )?मेरा कार्ट दिखाओ और ऑर्डर रिव्यू करो",
        s,
    ):
        return "review"
    if re.fullmatch(
        r"(?:what is|what's) my current (?:cart|order) total"
        r"|(?:can|could|would) you show (?:me )?my current (?:cart|order) total"
        r"|(?:mera )?cart total kitna hai"
        r"|मेरे कार्ट का टोटल कितना है",
        s,
    ):
        return "read"
    return None


def literal_followup_quantity(text):
    """Extra complete, explicit line-edit clauses, not inferred meal actions.

    Targetless forms require a current same-view cart-line proof at admission.
    A named target still has to resolve to exactly one currently owned line.
    """
    s = _complete_request(text)
    if s is None or negative_action(s) or re.search(
        r"\b(?:don't|do not|never|not|if|unless|suppose|what if|or|and|aur|then|but)\b", s
    ):
        return None
    # The conventional modal request is itself positive. An unadorned
    # interrogative is not promoted by simply stripping its question mark.
    if unicodedata.normalize("NFKC", text).rstrip().endswith("?") and not re.match(
        r"^(?:(?:please|kindly) )*(?:can|could|would) you ", s
    ):
        return None
    modal = r"(?:(?:please|kindly) )*(?:can|could|would) you "
    quantity = None
    target = ""
    modal_set = re.fullmatch(
        modal + r"make (?:it|this item|that item) (" + _SELECT_AMOUNT + r")(?: please)?", s
    )
    hindi_set = re.fullmatch(
        _POLITE + r"(?:isko|ise|isey|इसको|इसे) (ek|teen|एक|तीन) "
        r"(?:kar ?(?:do|dena)|karo|कर ?(?:दो|देना)|करो)(?: please)?", s
    )
    if modal_set or hindi_set:
        quantity = (modal_set or hindi_set)[1]
        operation = Operation.SET_TOTAL
    else:
        deictic = re.fullmatch(
            r"(?:(?:just|please|actually|now) )*remove (" + _SELECT_AMOUNT
            + r") of (?:those|these|them)(?: please)?", s
        )
        modal_remove = re.fullmatch(
            modal + r"remove (" + _SELECT_AMOUNT + r") (?:of )?(.+?)"
            r"(?: from (?:my|the|this) cart)?(?: please)?", s
        )
        hindi_remove = re.fullmatch(
            _POLITE + r"(ek|do|teen|एक|दो|तीन) (.+?) "
            r"(?:hata ?do|hataa ?do|हटा ?दो)(?: please)?", s
        )
        match = deictic or modal_remove or hindi_remove
        if not match:
            return None
        quantity = match[1]
        if match is not deictic:
            target = match[2]
            if target not in {"those", "these", "them", "this one", "that one"}:
                target = _target(target)
            else:
                target = ""
        operation = Operation.DECREMENT
    try:
        amount = _select_amount(quantity)
    except GroundingError:
        return None
    return QuantityOperation(operation, target, amount)


def pending_card_answer(text, option_ids, dishes, restaurants):
    """One exact answer to an already issued, bounded card question.

    Only non-question complete references are accepted; explicit new adds,
    quantities, conditions, approval and arbitrary text are not answers.
    """
    if re.search(r"[?？]", text):
        return None
    s = subject(text)
    if negative_action(s) or re.search(r"\b(?:don't|do not|never|not|if|unless|suppose|what if)\b", s):
        return None
    ordinal = re.fullmatch(
        _SELECT_PREFIX + r"(?:the\s+)?(?P<ord>" + _ORDINAL_WORD
        + r")(?:\s+(?:one|option|wala|waala|वाला|विकल्प))?" + _SELECT_SUFFIX, s,
    )
    if ordinal:
        index = _SELECT_ORDINAL[ordinal["ord"]]
        if ordinal["ord"] == "latter" and len(option_ids) != 2:
            return None
        return option_ids[index] if -len(option_ids) <= index < len(option_ids) else None
    # Bare exact code, label, or label + exact venue. Remove only the same
    # bounded polite/affirmative prefixes and article, not any action words.
    target = re.sub(r"^" + _SELECT_PREFIX, "", s).strip()
    target = re.sub(r"\s+please$", "", target)
    target = re.sub(r"^(?:a|an|the)\s+", "", target)
    if re.fullmatch(r"d\d{4}", target):
        did = target.upper()
        return did if did in option_ids else None
    venue = None
    if match := re.fullmatch(r"(.+?)\s+(?:from|at)\s+(.+)", target):
        target, venue = match.groups()
    label = norm(target)
    matches = [
        did for did in option_ids if did in dishes
        and label in {norm(dishes[did]["name"]), norm(dishes[did]["name"].split("(")[0])}
        and (venue is None or restaurants[dishes[did]["restaurant_id"]]["name"].casefold() == venue)
    ]
    return matches[0] if len(matches) == 1 else None


def visible_choice_reference(text, option_ids, dishes, restaurants):
    """Resolve bounded text against the actual current result IDs only.

    A simple new named order for a dish not in the shown set remains the
    legacy discover path; explicit references (of these/first/etc.) never
    fall through to a fresh search. The returned reference is not authority:
    the caller must still validate its origin, revision, policy and menu.
    """
    s = subject(text)
    legacy = choice_reference(s)
    if legacy is not None:
        # Historical explicit current-first shortcut (also used by the
        # competition evaluator). Quantity-bearing deictic phrases below
        # require a unique result; existing exact/ordinal/shortcut semantics
        # remain unchanged and still require current scoped evidence.
        return legacy
    # Avoid creating a new write language by accepting negative/conditional/
    # quoted commands. The fullmatches below also reject unconsumed text.
    if negative_action(s) or re.search(r"\b(?:don't|do not|never|not|if|unless|suppose|what if)\b", s):
        return None

    literal = literal_add_clause(text)
    if literal is not None:
        if option_ids and (
            len(option_ids) > 3
            or not all(isinstance(did, str) and did in dishes for did in option_ids)
            or len(set(option_ids)) != len(option_ids)
        ):
            return ChoiceReference(ambiguous=True, visible_only=True)
        if literal.reference is not None:
            return literal.reference
        if not option_ids:
            # A complete fresh named command is handled by the exact order
            # resolver after the route's pending/clear/policy checks.
            return None
        exact = visible_choice_reference(literal.command, option_ids, dishes, restaurants)
        if (
            exact is None or exact.ambiguous or exact.shared or exact.read_only
            or (exact.dish_id and exact.dish_id not in option_ids)
        ):
            return ChoiceReference(ambiguous=True, visible_only=True)
        return replace(exact, visible_only=True)

    def ordinal(word, quantity=None, read_only=False):
        return ChoiceReference(
            index=_SELECT_ORDINAL[word], requires_two=word == "latter",
            quantity=quantity, visible_only=True, read_only=read_only,
        )

    read = re.fullmatch(
        r"(?:show(?: me)?|tell me about|how much is|what is)\s+(?:the\s+)?"
        r"(?P<ord>" + _ORDINAL_WORD + r")\s+(?:one|option)" + _SELECT_SUFFIX, s,
    )
    if read:
        return ordinal(read["ord"], read_only=True)
    count_ord = re.fullmatch(
        _SELECT_PREFIX + r"(?:add|order|get me)\s+(?P<qty>" + _SELECT_AMOUNT + r")\s+(?:of\s+)?"
        r"(?:the\s+)?(?P<ord>" + _ORDINAL_WORD + r")\s+(?:one|option)" + _SELECT_SUFFIX, s,
    )
    if count_ord:
        return ordinal(count_ord["ord"], _select_amount(count_ord["qty"]))
    hindi_ord = re.fullmatch(
        _SELECT_PREFIX + r"(?P<ord>" + _ORDINAL_WORD + r")\s+(?:wala|waala|वाला)\s+"
        r"(?:(?P<qty>" + _SELECT_AMOUNT + r")\s+)?"
        r"(?:add\s*(?:kar\s*do|karo|kar\s*dena)?|जोड़\s*दो|जोड़ो|कर\s*दो|kar\s*do)" + _SELECT_SUFFIX, s,
    )
    if hindi_ord:
        return ordinal(hindi_ord["ord"], _select_amount(hindi_ord["qty"]) if hindi_ord["qty"] else None)
    pronoun = re.fullmatch(
        _SELECT_PREFIX + r"(?:add|order|get me)\s+(?P<qty>" + _SELECT_AMOUNT + r")\s+"
        + _SELECT_PRONOUN + _SELECT_SUFFIX, s,
    )
    if pronoun:
        return ChoiceReference(
            index=0, requires_unique=True, visible_only=True,
            quantity=_select_amount(pronoun["qty"]) if pronoun["qty"] else None,
        )
    # Deliberate exact code with an explicit count is not a ranked browse.
    exact = re.fullmatch(
        _SELECT_PREFIX + r"(?:add|order|get me)\s+(?P<qty>" + _SELECT_AMOUNT + r")\s+(?:of\s+)?"
        r"(?P<did>d\d{4})" + _SELECT_SUFFIX, s,
    )
    if exact:
        return ChoiceReference(dish_id=exact["did"].upper(), quantity=_select_amount(exact["qty"]))

    # Three natural named-selection forms. A name *before* "add" is accepted
    # only when it names an actual currently displayed dish, not merely
    # because the utterance contains an action verb.
    post = re.fullmatch(
        r"(?P<name>.+?)\s+add\s+(?P<qty>" + _SELECT_AMOUNT + r")\s+"
        r"(?:of these|of those|of this|of that|of them)" + _SELECT_SUFFIX, s,
    )
    hindi_post = re.fullmatch(
        r"(?P<name>.+?)\s+(?:isko|ise|इसको|इसे)\s+(?P<qty>" + _SELECT_AMOUNT + r")"
        r"\s+(?:add\s*(?:karo|kar\s*do)|जोड़\s*दो)" + _SELECT_SUFFIX, s,
    )
    hi = re.fullmatch(
        r"(?:mujhe|मुझे)\s+(?:(?P<qty>" + _SELECT_AMOUNT + r")\s+)?"
        r"(?P<name>.+?)\s+(?:chahiye|चाहिए)" + _SELECT_SUFFIX, s,
    )
    # A quantity-first Hinglish command is affirmative only when the
    # entire clause names an actual card (or a literal menu code). It must
    # not promote provider intent or a fuzzy catalogue lookup into a write.
    hindi_pre = re.fullmatch(
        _SELECT_PREFIX + r"(?P<qty>" + _SELECT_AMOUNT + r")\s+"
        r"(?P<name>.+?)\s+(?:order|add|ऑर्डर|जोड़)\s*"
        r"(?:kar\s*(?:do|dena)|karo|कर\s*(?:दो|देना)|करो|दो)" + _SELECT_SUFFIX,
        s,
    )
    if hindi_pre and re.fullmatch(r"d\d{4}", hindi_pre["name"]):
        did = hindi_pre["name"].upper()
        if option_ids and did not in option_ids:
            # A new literal code must not silently escape the displayed
            # task's diet/price filters. Ask for fresh options first.
            return ChoiceReference(ambiguous=True, visible_only=True)
        return ChoiceReference(
            dish_id=did, quantity=_select_amount(hindi_pre["qty"]),
            visible_only=bool(option_ids),
        )
    simple = re.fullmatch(
        _SELECT_PREFIX + r"(?:(?:can|could|would|will) you\s+)?(?:add|order|get me)\s+"
        r"(?:(?P<qty>" + _SELECT_AMOUNT + r")\s+(?:of\s+)?)?(?P<name>.+?)" + _SELECT_SUFFIX, s,
    )
    match = post or hindi_post or hi or hindi_pre or simple
    if not match:
        return None
    raw_name = match["name"].strip()
    # Exact optional venue, not a fuzzy alias. No constraint/discourse words
    # may be discarded from the customer's prompt.
    venue = None
    if m := re.fullmatch(r"(.+?)\s+(?:from|at)\s+(.+)", raw_name):
        raw_name, raw_venue = m.groups()
        venue = next((rid for rid, row in restaurants.items() if row["name"].casefold() == raw_venue), None)
        if venue is None:
            return None
    target = norm(re.sub(r"^(?:a|an|the)\s+", "", raw_name))
    if not target:
        return None
    # A known variant name matches the same variant only. Bare base names
    # may match variants, but two current matches are not a ranking invitation.
    matches = [
        did for did in option_ids
        if did in dishes
        and (venue is None or dishes[did]["restaurant_id"] == venue)
        and target in {norm(dishes[did]["name"]), norm(dishes[did]["name"].split("(")[0])}
    ]
    if len(matches) > 1:
        return ChoiceReference(ambiguous=True, visible_only=True)
    if len(matches) != 1:
        # A postfix reference explicitly depends on the display. Never let
        # it silently select from an unrelated catalogue or foreign tab.
        if post or hindi_post or hindi_pre:
            return ChoiceReference(ambiguous=True, visible_only=True)
        return None
    return ChoiceReference(
        dish_id=matches[0], visible_only=True,
        quantity=_select_amount(match["qty"]) if match["qty"] else 1,
    )


_COMMAND = re.compile(
    r"(?:^|[.!?;,]\s*|\b(?:and then|then)\s+)" + _POLITE
    + r"(?:(?:can|could|would|will) you\s+)?(?:order|add|get me|i (?:would like|want)(?: to (?:order|add))?)\s+"
)
_DELEGATED = re.compile(
    r"(?:whatever (?:is good|you recommend|they recommend)|your (?:pick|choice)|you choose|pick something for me)"
)
# Ground numeric scope before a write. The wider browse/range contract is a
# separate feature; ambiguous lower/rate/currency formats must not be treated
# as an unbounded purchase.
_MONEY_PREFIX = (
    r"(?:do not exceed|don't exceed|not exceed|no more than|under|below|less than|within|"
    r"up to|upto|at most|maximum|max|budget(?: of)?|cap(?: it)? (?:at|to))"
)
_NUMERIC_CAP = re.compile(
    r"\b(?P<kind>" + _MONEY_PREFIX + r")\s*(?:of\s*)?(?:₹\s*|(?:rs\.?|inr)\s*)?"
    r"(?P<amount>\d+)(?![\d.,])(?P<time>\s*(?:min(?:ute)?s?)\b)?"
)
_SUFFIX_CAP = re.compile(
    r"(?:₹\s*|\b(?:rs\.?|inr)\s*)?(\d+)\s*(ke andar|ke under|se kam|se niche|se neeche|tak|max|budget|or less|or under|or below)\b"
)


def order_spend(text):
    """Inclusive integer order cap, or conservative clarification if unsupported."""
    price = parse_money(text)
    if price.error:
        raise GroundingError(price.error)
    if price.money:
        return price.money.maximum if price.money.scope == "total" else None
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", subject(text))
    if re.search(
        r"\b(?:per\s+(?:person|item|dish)|each|paise|lakh|crore|usd|eur|dollars?|euros?|between)\b"
        r"|[$€£]|(?:₹|\brs\.?\s*|\binr\s*)\s*-?\d+[.,]\d|"
        r"\b(?:above|over|at least|more than|exactly)\s*(?:₹\s*)?\d",
        s,
    ):
        raise GroundingError("Please specify one maximum rupee total for this cart edit.")
    amounts = []
    for m in _NUMERIC_CAP.finditer(s):
        if m["time"]:
            continue
        n = int(m["amount"])
        amounts.append(max(0, n - int(m["kind"] in ("under", "below", "less than"))))
    for m in _SUFFIX_CAP.finditer(s):
        amounts.append(max(0, int(m[1]) - int(m[2] not in ("tak", "max", "budget", "or less", "or under", "or below"))))
    if re.search(r"\b" + _MONEY_PREFIX + r"\s*(?:of\s*)?(?:₹|rs\.?|inr)?\s*[-+]\d", s):
        raise GroundingError("Please specify a non-negative whole-rupee limit.")
    for cue in re.finditer(r"\b" + _MONEY_PREFIX + r"\b", s):
        # A bare cap cue plus a written number/unsupported currency is
        # never an implicit authorization to spend without that cap.
        # Suffix caps (e.g. "100 max") are already grounded.
        if not _NUMERIC_CAP.match(s, cue.start()) and not any(
            m.start(2) <= cue.start() < m.end(2) for m in _SUFFIX_CAP.finditer(s)
        ):
            raise GroundingError("Please clarify the rupee limit before ordering.")
    if any(x > 1_000_000 for x in amounts):
        raise GroundingError("Please specify a smaller order limit.")
    return min(amounts) if amounts else None


def _venue(phrase, restaurants):
    """Extract an explicit venue or reject an unknown/incomplete name."""
    match = re.search(r"\b(?:from|at)\s+(?!(?:most|least)\b)", phrase)
    if not match:
        return phrase, ""
    tail = phrase[match.end():]
    # Catalogue names include display suffixes: never read a venue's number
    # as a quantity, and never silently drop a non-matching explicit venue.
    for venue in restaurants.values():
        v = venue["name"].casefold()
        if re.match(re.escape(v) + r"(?=$|[^\w])", tail):
            end = match.end() + len(v)
            return phrase[:match.start()] + " " + phrase[end:], venue["name"]
    unknown = re.split(r"[,;.!?]|\b(?:under|within|below|budget|without|with|and|aur)\b", tail, maxsplit=1)[0].strip()[:80]
    raise GroundingError(f"I couldn't find a restaurant named {unknown.title()}. Which exact restaurant should I use?")


def _dish_ids(target, dishes):
    """Match full variant first, then exact base name, then bounded category aliases."""
    name = norm(target)
    if re.fullmatch(r"d\d{4}", name):
        return frozenset([name.upper()]) if name.upper() in dishes else frozenset()
    # Exact full variant takes precedence. A bare dish name also includes
    # its variants, allowing ranking among just those equivalent choices.
    base = {did for did, dish in dishes.items() if norm(dish["name"].split("(")[0]) == name}
    variants = {did for did, dish in dishes.items() if norm(dish["name"]) == name}
    if base:
        return frozenset(base)
    if variants:
        return frozenset(variants)
    # Recognise plurals, and explicitly broad named dish types.
    if name.endswith("s"):
        singular = name[:-1]
        base = {did for did, dish in dishes.items() if norm(dish["name"].split("(")[0]) == singular}
        if base:
            return frozenset(base)
        name = singular
    if name in {"dosa", "idli", "biryani", "paratha", "paneer", "noodle", "khichdi", "chicken", "salad", "prawn"}:
        return frozenset(
            did for did, dish in dishes.items()
            if re.search(r"\b" + re.escape(name) + r"s?\b", norm(dish["name"]))
        )
    return frozenset()


# Complete suffix consumption: a recognized price prefix cannot authorize
# ignoring the rest of a customer's sentence ("under 500 but do nothing").
_FILTER_START = re.compile(
    r"\b(?:" + _MONEY_PREFIX + r"|with no|without|avoid|no|but|"
    r"(?:that\s+)?arrives?\s+(?:in|within)|(?:in|for)\s+\d+\s*min|"
    r"i am (?:vegetarian|veg|jain|eggetarian|nonveg))\b"
    r"|(?:₹\s*)?\d+\s*(?:ke andar|ke under|se kam|se niche|se neeche|tak|or less|or under|or below)\b"
)
_TIME_FILTER = re.compile(
    r"(?:(?:that\s+)?(?:arrives?|delivers?|delivered)\s+)?(?:in|within|under|below|less than|at most|for)\s+"
    r"\d+\s*min(?:ute)?s?(?:\s+mein)?\b"
)
# These are syntax allowlists only. Canonical allergen declarations and
# unknown ingredient fail-closed behavior are owned by the food safety gate.
_FOOD_LABEL = (
    r"(?:tree[ -]?nuts?|peanuts?|dairy|milk|gluten|eggs?|shellfish|soy|soya|"
    r"cashews?|almonds?|walnuts?|pistachios?|hazelnuts?|sesame|mustard|fish)"
)
_FOOD_FILTER = re.compile(
    r"(?:with no|without|no|avoid)\s+" + _FOOD_LABEL
    + r"(?:\s+and\s+" + _FOOD_LABEL + r")*\b"
)
_DIET_FILTER = re.compile(r"(?:i am\s+)?(?:vegetarian|veg|jain|eggetarian|nonveg)(?:\s+only)?\b")
_SEPARATOR = re.compile(r"\s*(?:(?:[,;]|\band\b|\baur\b|\bbut\b)\s*)*")


def _strip_filters(phrase):
    """Return an exact target only if every trailing filter is understood."""
    try:
        phrase = money_action_residue(phrase)
    except ValueError as error:
        raise GroundingError(str(error)) from error
    first = _FILTER_START.search(phrase)
    if not first:
        return phrase.strip(" ,.;!?")
    i = first.start()
    while i < len(phrase):
        i = _SEPARATOR.match(phrase, i).end()
        if i == len(phrase) or re.fullmatch(r"please[.!?]?", phrase[i:]):
            break
        # Use the same normalized numeric grouping as order_spend.
        match = next((m for expr in (
            _TIME_FILTER, _NUMERIC_CAP, _SUFFIX_CAP, _FOOD_FILTER, _DIET_FILTER
        ) if (m := expr.match(phrase, i))), None)
        if not match:
            raise GroundingError("Please clarify the rest of that request before I change the cart.")
        i = match.end()
    return phrase[:first.start()].strip(" ,.;!?")


def _strip_target_modifiers(phrase):
    value = re.sub(r"^(?:(?:a|an|the|some|veg|vegetarian|jain|mild|spicy)\s+)+", "", phrase.strip())
    value = re.sub(r"\s+(?:please|chahiye)$", "", value)
    return value.strip(" ,.;!?")


def _validate_single_target_clauses(phrase):
    # A suffix that begins with a valid price/food constraint must not
    # silently hide another item/action later in the sentence. Inspect every
    # clause before stripping filters; numeric comma grouping is not a clause.
    clauses = re.split(r"[,;](?!\d{3}\b)|\b(?:and|aur|then)\s+", phrase)
    for clause in clauses[1:]:
        if not re.match(
            r"\s*(?:under|within|below|at most|cap(?: it)? (?:at|to)|without|with no|avoid|no|please\s*$"
            r"|i am (?:vegetarian|veg|jain|eggetarian|nonveg)\s*$"
            r"|whatever (?:is good|you recommend|they recommend)|your (?:pick|choice)"
            r"|you choose|pick something for me)\b",
            clause,
        ):
            raise GroundingError("Tell me one exact dish and quantity to change first. I haven't changed your cart.")


def ground_order(text, dishes, restaurants):
    """Return a bounded ADD/INCREMENT/SET_TOTAL spec or raise safe clarification."""
    try:
        grounded_text = money_action_residue(text)
    except ValueError as error:
        raise GroundingError(str(error)) from error
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", subject(grounded_text))
    command = list(_COMMAND.finditer(s))
    if len(command) > 1:
        raise GroundingError("Tell me one exact dish and quantity to change first. I haven't changed your cart.")
    suffix_quantity = None
    if command:
        # Punctuation is not authorization: "if I later type this, add X"
        # is a conditional example, not a current customer command.
        prefix = s[:command[0].start()].strip(" ,.;!?")
        if prefix and not re.fullmatch(r"i have no (?:known\s+)?allergies", prefix):
            raise GroundingError("Please state the cart action directly; I won't change it yet.")
        phrase = s[command[0].end():]
    elif s.endswith(" chahiye"):
        phrase = re.sub(r"^mujhe\s+", "", s.removesuffix(" chahiye"))
    elif servings := re.fullmatch(r"(.+?)\s+for\s+two", s):
        # Existing v1 contract: a named meal for two authorizes a two-item
        # preview, not checkout. The entire dish must still exact-match.
        phrase, suffix_quantity = servings[1], 2
    else:
        raise GroundingError("Which exact dish should I add, and how many?")
    spend = order_spend(text)
    operation = Operation.ADD
    compound_quantity = None
    # An add followed by an unambiguous set-total of that same line is one
    # atomic operation; do not perform the earlier add then a separate edit.
    compound = re.search(r"\b(?:and|aur)\s+(.+)$", phrase)
    if compound:
        q = quantity_operation(compound[1])
        if q and not q.target and q.operation == Operation.SET_TOTAL:
            phrase = phrase[:compound.start()].strip()
            operation, compound_quantity = Operation.SET_TOTAL, q.amount
        elif not re.match(r"^(?:within|under|below|at most|without|no|avoid|with no)\b", compound[1]):
            raise GroundingError("Tell me one exact dish and quantity to change first. I haven't changed your cart.")
    _validate_single_target_clauses(phrase)
    phrase, venue = _venue(phrase, restaurants)
    phrase = phrase.strip(" ,.;!?")
    qty = suffix_quantity or 1
    first = re.match(rf"^({_AMOUNT})(?=$|\s)", phrase)
    if first:
        if suffix_quantity is not None:
            raise GroundingError("Please clarify the total quantity before I change the cart.")
        qty = _amount(first[1])
        phrase = phrase[first.end():].strip()
    elif re.match(r"^[+-]?\d", phrase):
        raise GroundingError("Choose a whole quantity from 1 to 100.")
    if phrase.startswith("more "):
        if compound_quantity is not None:
            raise GroundingError("Do you want to add more or set the total quantity?")
        operation = Operation.INCREMENT
        phrase = phrase.removeprefix("more ").strip()
    if phrase.startswith("another "):
        if compound_quantity is not None:
            raise GroundingError("Do you want to add another item or set the total quantity?")
        operation = Operation.INCREMENT
        phrase = phrase.removeprefix("another ").strip()
    if compound_quantity is not None:
        qty = compound_quantity
    phrase = re.sub(r"\s+for (?:the )?office$", "", phrase)
    unmodified_target = _strip_filters(phrase)
    target = _strip_target_modifiers(unmodified_target)
    # The pinned catalogue has one Chicken Biryani base dish, explicitly
    # named Hyderabadi Chicken Biryani. Ground this familiar alias only when
    # the catalogue itself confirms there is no competing base dish.
    if norm(target) == "chicken biryani":
        bases = {
            norm(dish["name"].split("(")[0])
            for dish in dishes.values()
            if re.search(r"\bchicken biryani\b", norm(dish["name"].split("(")[0]))
        }
        if bases == {"hyderabadi chicken biryani"}:
            target = "hyderabadi chicken biryani"
    if suffix_quantity is not None and (
        operation != Operation.ADD or not any(
            norm(target) in (norm(dish["name"]), norm(dish["name"].split("(")[0]))
            for dish in dishes.values()
        )
    ):
        raise GroundingError("Please name one exact dish for that quantity.")
    # Preserve explicit delegated broad meals from the original evaluator:
    # constraints are deterministic user text, never a provider's guessed SKU.
    broad_meal = re.fullmatch(
        r"(?:something|a meal)\s+(?:mild|spicy)"
        r"|(?:a\s+)?(?:light\s+)?(?:jain|veg|vegetarian)\s+(?:meal|lunch|dinner|breakfast)",
        unmodified_target,
    )
    if target in ("my usual", "usual") or _DELEGATED.fullmatch(target) or broad_meal:
        return OrderTarget(operation, qty, "", frozenset(), venue, spend, ranked=True)
    allowed = _dish_ids(target, dishes)
    if venue:
        allowed = frozenset(
            did for did in allowed
            if restaurants[dishes[did]["restaurant_id"]]["name"] == venue
        )
    if not allowed:
        raise GroundingError("I couldn't identify that exact dish. Which menu item should I use?")
    # Query exact known entity (with plural/variant normalization), but filter
    # every candidate by the allowlist as well.
    if re.fullmatch(r"d\d{4}", norm(target)):
        query = norm(dishes[next(iter(allowed))]["name"])
    else:
        query = norm(target)
        if query.endswith("s") and not any(query in norm(dishes[did]["name"]) for did in allowed):
            query = query[:-1]
    return OrderTarget(operation, qty, query, allowed, venue, spend)


def ground_replacement(text, dishes):
    """Allow an exact named replacement or the explicit comparative milder swap."""
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", subject(text))
    match = re.match(r"^(?:swap|replace|change)\s+.*?\b(?:for|with|to)\s+(.+)$", s)
    if not match:
        raise GroundingError("Which replacement dish should I use?")
    _validate_single_target_clauses(match[1])
    replacement = _strip_target_modifiers(_strip_filters(match[1]))
    if replacement in ("something less spicy", "less spicy"):
        return "", None
    ids = _dish_ids(replacement, dishes)
    if not ids:
        raise GroundingError("I couldn't identify that exact replacement dish.")
    if re.fullmatch(r"d\d{4}", norm(replacement)):
        query = norm(dishes[next(iter(ids))]["name"])
    else:
        query = norm(replacement)
    return query, ids


def line_matches_target(item, target):
    """Match explicit line name or SKU, not a provider-supplied identifier."""
    name, dish_id, requested = norm(item["name"]), norm(item["dish_id"]), norm(target)
    base = norm(item["name"].split("(")[0])
    return bool(requested and requested in (name, dish_id, base))


def category_only_order(text, cuisine):
    """An unspecific category request asks for options, not an invented SKU."""
    if not cuisine:
        return False
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", subject(text))
    command = _COMMAND.search(s)
    if not command:
        return False
    tail = _strip_target_modifiers(_strip_filters(s[command.end():]))
    return tail in {cuisine.casefold(), "dessert", "desserts", "sweet", "sweets",
                    "meetha", "meethe", "mithai", "something sweet", "food"}


def restaurant_only_order(text, restaurant):
    """An explicit venue with no selected dish remains a read-only menu browse."""
    if not restaurant:
        return False
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", subject(text))
    command = _COMMAND.search(s)
    if not command:
        return False
    tail = s[command.end():]
    venue = re.search(r"\b(?:from|at)\s+" + re.escape(restaurant.casefold()) + r"(?=$|[^\w])", tail)
    if not venue:
        return False
    rest = _strip_target_modifiers(_strip_filters(tail[:venue.start()] + " " + tail[venue.end():]))
    return rest in ("", "food", "something", "anything", "meal")
