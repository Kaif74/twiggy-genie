"""Optional, grounded conversational phrasing for read-only discovery replies.

The model selects audited language fragments, not free-form claims or actions.
Catalog cards and transactional/safety messages stay server-authoritative.
"""

import asyncio
import json
import os
import re

import httpx
from sqlalchemy.exc import SQLAlchemyError

from .intent import model_config
from .quota import QuotaExceeded, reserve_chat_request

REPLY_TIMEOUT = 4
TOOL_NAME = "choose_reply"
READ_ONLY_TOOLS = {"view_cart", "search_restaurants", "get_menu"}
# Do not replace future/specialized messages just because their kind is known.
GENERIC_TEXT = {
    "options": {
        "Here’s what I found. Which would you like?",
        "Yeh options kaise hain?",
    },
    "no_match": {
        "I couldn’t find a matching option in your city under these restrictions. Would you like another dish?",
    },
}

# The same semantic slots are rendered in the current user's language/script.
# Neither the tool arguments nor its free-form content reach the customer.
PHRASES = {
    "en": {
        "options": {
            "openers": {
                "direct": "Here’s what I found.",
                "warm": "Take a look at these suggestions.",
                "together": "Let’s look at these choices.",
                "dessert": "Here are the dessert suggestions I found.",
            },
            "questions": {
                "choose": "What looks good to you?",
                "refine": "See anything you like, or should we narrow the search?",
                "try": "Would you like to try one of these?",
            },
        },
        "no_match": {
            "openers": {
                "direct": "I didn’t find a match with the current filters.",
                "warm": "Nothing quite matched the current filters this time.",
                "together": "I couldn’t find a dish within the current restrictions.",
            },
            "questions": {
                "choose": "What else sounds good?",
                "refine": "Would you like to look for a different dish?",
                "try": "Is there another cuisine you’re in the mood for?",
            },
        },
    },
    "hinglish": {
        "options": {
            "openers": {
                "direct": "Yeh options dekhiye.",
                "warm": "In suggestions par ek nazar daaliye.",
                "together": "Chaliye, in options ko dekhte hain.",
                "dessert": "Yeh rahe dessert ke suggestions.",
            },
            "questions": {
                "choose": "Kaunsa pasand aaya?",
                "refine": "Kuch pasand aaya ya aur options dekhein?",
                "try": "Inmein se kuch try karna hai?",
            },
        },
        "no_match": {
            "openers": {
                "direct": "In filters ke saath koi match nahi mila.",
                "warm": "In sharton ke saath iss baar koi match nahi mila.",
                "together": "Maujooda filters mein koi matching dish nahi mili.",
            },
            "questions": {
                "choose": "Aur kya khane ka mann hai?",
                "refine": "Koi doosri dish dekhein?",
                "try": "Koi aur cuisine try karna hai?",
            },
        },
    },
    "hi": {
        "options": {
            "openers": {
                "direct": "ये सुझाव देखिए।",
                "warm": "इन सुझावों पर एक नज़र डालिए।",
                "together": "चलिए, इन विकल्पों को देखते हैं।",
                "dessert": "ये रहे मिठाई के सुझाव।",
            },
            "questions": {
                "choose": "इनमें से क्या पसंद आया?",
                "refine": "कुछ पसंद आया या और विकल्प देखें?",
                "try": "इनमें से कुछ आज़माना चाहेंगे?",
            },
        },
        "no_match": {
            "openers": {
                "direct": "इन शर्तों के साथ कोई विकल्प नहीं मिला।",
                "warm": "इन शर्तों में इस बार कुछ मेल नहीं खाया।",
                "together": "मौजूदा शर्तों में कोई मेल खाता व्यंजन नहीं मिला।",
            },
            "questions": {
                "choose": "और क्या खाने का मन है?",
                "refine": "कोई दूसरा व्यंजन देखें?",
                "try": "कोई और किस्म का खाना आज़माएँ?",
            },
        },
    },
}


SINGLE_OPTION = {
    "en": {
        "openers": {
            "direct": "Here’s one suggestion.",
            "warm": "Take a look at this suggestion.",
            "together": "Let’s look at this option.",
            "dessert": "Here’s a dessert suggestion I found.",
        },
        "questions": {
            "choose": "How does it sound?",
            "refine": "Does this look good, or should we narrow the search?",
            "try": "Would you like to try it?",
        },
    },
    "hinglish": {
        "openers": {
            "direct": "Yeh option dekhiye.",
            "warm": "Iss suggestion par ek nazar daaliye.",
            "together": "Chaliye, yeh option dekhte hain.",
            "dessert": "Yeh raha ek dessert suggestion.",
        },
        "questions": {
            "choose": "Yeh kaisa laga?",
            "refine": "Yeh pasand aaya ya aur options dekhein?",
            "try": "Yeh try karna hai?",
        },
    },
    "hi": {
        "openers": {
            "direct": "यह सुझाव देखिए।",
            "warm": "इस सुझाव पर एक नज़र डालिए।",
            "together": "चलिए, इस विकल्प को देखते हैं।",
            "dessert": "यह रहा मिठाई का एक सुझाव।",
        },
        "questions": {
            "choose": "यह कैसा लगा?",
            "refine": "यह पसंद आया या और विकल्प देखें?",
            "try": "इसे आज़माना चाहेंगे?",
        },
    },
}


def _phrases(context):
    if context["outcome"] == "options" and context["option_count"] == 1:
        return SINGLE_OPTION[context["language"]]
    return PHRASES[context["language"]][context["outcome"]]


def enabled():
    return os.getenv("GENIE_CONTEXTUAL_REPLIES") == "1"


def reply_language(text, parsed_language):
    # Inspect script/limited language cues locally; do not send the text on.
    if re.search(r"[\u0904-\u0939\u0958-\u0961]", text):
        return "hi"
    if parsed_language == "hi" or re.search(
        r"\b(kuchh?|meetha|mitha|mithai|chahiye|teekha|kaisa|kaise|pasand)\b",
        text,
        re.IGNORECASE,
    ):
        return "hinglish"
    return "en"


def discovery_context(answer, trace, language):
    """Return only finite, validated facts for a successful generic browse."""
    kind = answer.get("kind")
    if (
        not isinstance(kind, str)
        or kind not in GENERIC_TEXT
        or not isinstance(answer.get("text"), str)
        or answer.get("text") not in GENERIC_TEXT[kind]
        or not trace
        or any(
            entry.get("name") not in READ_ONLY_TOOLS or entry.get("code") != "OK"
            for entry in trace
        )
    ):
        return None
    options = answer.get("options", [])
    if not isinstance(options, list) or not all(
        isinstance(row, dict) for row in options
    ):
        return None
    if (kind == "options" and not 1 <= len(options) <= 3) or (
        kind == "no_match" and options
    ):
        return None
    return {
        "outcome": kind,
        "option_count": len(options),
        "theme": "dessert"
        if options and all(row.get("cuisine") == "Desserts" for row in options)
        else "general",
        "language": language if language in PHRASES else "en",
    }


def _previous(context):
    # Persist only a one-turn outcome and previous phrasing codes. Revalidate
    # even stored data; never interpolate raw history, profile or tool output.
    if not isinstance(context, dict):
        return None
    kind = context.get("outcome")
    count = context.get("option_count")
    lang = context.get("language")
    if (
        not isinstance(kind, str)
        or kind not in GENERIC_TEXT
        or not isinstance(lang, str)
        or type(count) is not int
        or (kind == "options" and not 1 <= count <= 3)
        or (kind == "no_match" and count != 0)
        or lang not in PHRASES
    ):
        return None
    out = {"outcome": kind, "option_count": count, "language": lang}
    for key, choices in (
        ("opener", PHRASES[lang][kind]["openers"]),
        ("question", PHRASES[lang][kind]["questions"]),
    ):
        if isinstance(context.get(key), str) and context[key] in choices:
            out[key] = context[key]
    return out


def _body(model, context, last, openers, questions):
    return {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Choose a friendly conversational opener and a next question for a "
                    "food search response. The outcome and language are already validated. "
                    "The app displays the actual dish cards separately. If a previous "
                    "outcome is supplied, vary the wording when natural. Use the "
                    "dessert opener only for dessert suggestions; refine when a narrower "
                    "search may help, choose or try otherwise. A no-match outcome means "
                    "no suggestions were found. Return exactly one choose_reply call "
                    "using the allowed codes. Do not generate text, facts, or actions."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"current": context, "previous": _previous(last)},
                    separators=(",", ":"),
                    ensure_ascii=False,
                ),
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": TOOL_NAME,
                    "description": "Choose wording for the already determined search outcome.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "opener": {"type": "string", "enum": list(openers)},
                            "question": {"type": "string", "enum": list(questions)},
                        },
                        "required": ["opener", "question"],
                        "additionalProperties": False,
                    },
                },
            },
        ],
        "tool_choice": "required",
        "temperature": 0.4,
        "max_tokens": 100,
    }


def _plan(data, openers, questions):
    choices = data["choices"]
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Invalid reply")
    message = choices[0]["message"]
    if message.get("content") not in (None, ""):
        raise ValueError("Unexpected prose")
    calls = message["tool_calls"]
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("Invalid reply tool count")
    call = calls[0]
    function = call["function"]
    if call.get("type") != "function" or function.get("name") != TOOL_NAME:
        raise ValueError("Unexpected reply tool")
    arguments = function["arguments"]
    if isinstance(arguments, str):
        if len(arguments) > 512:
            raise ValueError("Oversized reply plan")
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict) or set(arguments) != {"opener", "question"}:
        raise ValueError("Invalid reply schema")
    opener, question = arguments["opener"], arguments["question"]
    if (
        not isinstance(opener, str)
        or opener not in openers
        or not isinstance(question, str)
        or question not in questions
    ):
        raise ValueError("Unknown phrasing code")
    return opener, question


async def contextualize(answer, usage, context, previous, user_id):
    """Replace only generic browse text, reserve one normal chat attempt.

    The caller has already checked opt-in, discovery mode and read-only trace.
    Returns next bounded context; failure leaves the original answer untouched.
    """
    meta = {"mode": "fallback", "attempted": False}
    usage["reply"] = meta
    if usage.get("live") is not True:
        meta["reason"] = "intent_fallback"
        return context
    config = model_config()
    if config is None:
        meta["reason"] = "configuration"
        return context
    model, base, key = config["model"], config["base"], config["key"]
    words = _phrases(context)
    openers = {
        name: text
        for name, text in words["openers"].items()
        if name != "dessert" or context["theme"] == "dessert"
    }
    questions = words["questions"]
    body = _body(model, context, previous, openers, questions)
    if "deepseek" in model.lower():
        body["thinking"] = {"type": "disabled"}
    try:
        reserve_chat_request(user_id)
    except QuotaExceeded as error:
        meta["reason"] = str(error)
        return context
    except (SQLAlchemyError, RuntimeError, OSError):
        meta["reason"] = "quota_check"
        return context
    meta["attempted"] = True
    try:
        # One small absolute deadline; no retry, no tool execution here.
        async with asyncio.timeout(REPLY_TIMEOUT):
            async with httpx.AsyncClient(timeout=REPLY_TIMEOUT) as client:
                path = base.rstrip("/")
                if not path.endswith("/chat/completions"):
                    path += "/chat/completions"
                response = await client.post(
                    path, json=body, headers={"Authorization": f"Bearer {key}"}
                )
                response.raise_for_status()
                data = response.json()
        served = data.get("model")
        if (
            isinstance(served, str)
            and key not in served
            and re.fullmatch(r"[\w.\-:/]{1,120}", served, re.ASCII)
        ):
            meta["served_model"] = served
        tokens = data.get("usage")
        if isinstance(tokens, dict):
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = tokens.get(field)
                if type(value) is int and 0 <= value <= 1000000:
                    meta[field] = value
        opener, question = _plan(data, openers, questions)
    except (TimeoutError, httpx.TimeoutException):
        meta["reason"] = "timeout"
        return context
    except (httpx.HTTPError, ImportError, OSError):
        meta["reason"] = "provider"
        return context
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        meta["reason"] = "invalid_plan"
        return context
    answer["text"] = f"{openers[opener]} {questions[question]}"
    meta["mode"] = "contextual"
    return {**context, "opener": opener, "question": question}
