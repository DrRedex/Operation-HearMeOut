"""Stage B2 (Model B): synthetic JSONL corpus for Translator SLM fine-tuning.

Generates ``train.jsonl`` (default 3,000 examples) and a locked
``val.jsonl`` (exactly 200 examples) of everyday conversational and
assistive scenarios. Every example is a full SFT record:

- ``payload`` — a cleanly serialized :class:`SLMInputPayload` that
  round-trips through ``SLMInputPayload.model_validate(...)``,
- ``target_response`` — validated spoken English (``SLMOutput``),
- ``chatml`` — the Qwen3 ChatML prompt rendered via
  ``payload.to_chatml(target_response=..., disable_thinking_prefill=True)``
  (empty think-block prefill ⇒ thinking suppressed),
- metadata for verification/error analysis that never leaks into the
  prompt: ``example_id``, ``scenario``, ``is_noisy``, ``noise_ops``, and
  ``clean_gestures`` (the ground-truth pre-corruption sequence).

The corpus is *synthetic but scenario-rich*: greetings/farewells,
water/food/bathroom/help/stop/wait requests, pain/tired/hungry/thirsty/
sad/happy states, home/work/school/doctor/emergency situations, WHAT /
WHERE / WHEN / WHO / HOW questions, and multi-turn disambiguation pairs
where the *same* clean gloss sequence means something different depending
on the 3-turn dialogue context.

A--Z fingerspelling scenarios combine core signs with coalesced
``SPELL:`` tokens (``SPELL:F-A-I-Z``) for spelled names (``FAIZ``,
``NOAH``, ...), cities/places, coffee/food orders, and out-of-vocabulary
items — mirroring the exact token form :class:`UtteranceAccumulator`
produces, so the SLM learns to fold spelled words into natural speech.

A deterministic :class:`NoiseInjector` corrupts a controlled 25–30% of
examples (drop / duplicate / confusable-swap at the whole-gesture level,
plus letter-drop / letter-duplication / letter-swap *inside* "SPELL:"
tokens, low-confidence band ``[0.35, 0.55]``) while preserving
``target_response`` and ``context`` so the model learns to use
conversation context to disambiguate noise.

Determinism contract: given the same ``seed``, the exact same
``train.jsonl``, ``val.jsonl``, and ``dataset_report.json`` bytes are
produced (independent of Python hash randomization; ``sort_keys`` JSON,
seeded :class:`random.Random` streams). Train and val are guaranteed
disjoint w.r.t. exact ``(context, clean_gestures, target_response)`` keys
because val is drawn from the general scenario pool only and train
rejects any sampled key that collides with val.

Run from the repository root::

    python model_b/generate_dataset.py --outdir model_b/data
    # or
    python -m model_b.generate_dataset --seed 178 --train-size 3000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

# Make ``python model_b/generate_dataset.py`` work from the repo root even
# without an installed package (mirrors verify_stageB1.py's bootstrap).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_b.noise_injector import (
    CLEAN_CONF_MAX,
    CLEAN_CONF_MIN,
    NoiseInjector,
)
from model_b.slm_schema import (
    ContextTurn,
    GestureToken,
    SLMInputPayload,
    SLMOutput,
    make_spelled_token,
)

# -- tuning knobs (Stage B2 contract) -------------------------------------

#: Default master seed; locked after checking the noise-rate window.
DEFAULT_SEED: int = 178
#: Default train split size (must land in ``[2000, 4000]``).
DEFAULT_TRAIN_SIZE: int = 3000
#: Default validation split size (locked at 200).
DEFAULT_VAL_SIZE: int = 200
#: Target per-example noise probability.
DEFAULT_NOISE_RATE: float = 0.275
#: Strict corruption window enforced by ``verify_stageB2.py``.
MIN_NOISE_RATE: float = 0.25
MAX_NOISE_RATE: float = 0.30
#: Default output directory (repo ``model_b/data/``).
DEFAULT_OUT_DIR: Path = Path(__file__).resolve().parent / "data"
#: How many sampled candidates may be skipped per row before giving up.
_MAX_RETRY_ATTEMPTS: int = 300

#: Probability that a given gesture token receives an optional EMG grip.
EMG_ATTACH_PROB: float = 0.35


@dataclass(frozen=True)
class ScenarioSample:
    """One clean synthetic scenario before noise injection."""

    scenario: str
    context: list[dict[str, str]]  # [{"speaker", "text"}]
    gestures: tuple[str, ...]  # clean gloss sequence (never IDLE)
    target_response: str


@dataclass(frozen=True)
class DisambiguationPair:
    """Two contextually *different* meanings for the same clean glosses."""

    name: str
    gestures: tuple[str, ...]
    context_a: list[dict[str, str]]
    target_a: str
    context_b: list[dict[str, str]]
    target_b: str


# -- template helpers ------------------------------------------------------


def _turn(speaker: str, text: str) -> dict[str, str]:
    return {"speaker": speaker, "text": text}


TemplateFn = Callable[[random.Random], ScenarioSample]


def _tpl(
    scenario: str,
    ctx_options: list[tuple[dict[str, str], ...]],
    gesture_options: list[tuple[str, ...]],
    target_options: list[str],
) -> TemplateFn:
    """Build a scenario generator: pick context / gestures / wording."""
    def gen(rng: random.Random) -> ScenarioSample:
        ctx = list(rng.choice(ctx_options))
        return ScenarioSample(
            scenario=scenario,
            context=[dict(t) for t in ctx],
            gestures=tuple(rng.choice(gesture_options)),
            target_response=rng.choice(target_options),
        )

    return gen


_NAMES = ("Alex", "Sam", "Jordan", "Casey", "Riley")


# -- fingerspelling scenario helpers ---------------------------------------

#: Words spelled letter-by-letter (must contain only A-Z; kept short so
#: every example stays well under the token ceiling).
SPELL_NAMES: tuple[str, ...] = ("FAIZ", "NOAH", "ELENA", "OMAR", "LINA",
                                "MAYA", "ARIA", "LEO", "NOOR", "ZARA")
SPELL_CITIES: tuple[str, ...] = ("PARIS", "TOKYO", "BERLIN", "CAIRO",
                                 "LIMA", "OSLO", "SEOUL", "MILAN",
                                 "DUBAI", "RIO")
SPELL_DRINKS: tuple[str, ...] = ("LATTE", "MOCHA", "CAPPUCCINO",
                                 "ESPRESSO", "MACCHIATO")
SPELL_FOOD: tuple[str, ...] = ("TACO", "PANINI", "SANDWICH", "BURRITO",
                               "PIZZA", "SALAD")
#: Out-of-vocabulary everyday items (no core-sign equivalent exists).
SPELL_ITEMS: tuple[str, ...] = ("BATTERY", "CHARGER", "PASSPORT",
                                "RECEIPT", "TOWEL", "TICKET", "MAP")


def _spell_tpl(
    scenario: str,
    ctx: tuple[dict[str, str], ...],
    prefix: tuple[str, ...],
    words: tuple[str, ...],
    targets: Callable[[str], tuple[str, ...]],
    suffix: tuple[str, ...] = (),
) -> TemplateFn:
    """Scenario template: core sign(s) + one coalesced ``SPELL:`` token.

    ``targets(word)`` returns the candidate spoken phrasings for the raw
    spelled word (e.g. ``"FAIZ"`` -> ``"Faiz"``); the token itself is
    rendered via :func:`make_spelled_token` so it matches the exact
    ``SPELL:F-A-I-Z`` form the accumulator emits.
    """
    def gen(rng: random.Random) -> ScenarioSample:
        word = rng.choice(words)
        return ScenarioSample(
            scenario=scenario,
            context=[dict(t) for t in ctx],
            gestures=prefix + (make_spelled_token(word),) + suffix,
            target_response=rng.choice(targets(word)),
        )

    return gen


def _spelled_name(word: str) -> str:
    """``"FAIZ"`` -> ``"Faiz"`` (Display Name case for natural speech)."""
    return word.title()


def _spelled_common(word: str) -> str:
    """``"LATTE"`` -> ``"latte"`` (common-noun case for orders/items)."""
    return word.lower()


def _introduce(rng: random.Random) -> ScenarioSample:
    name = rng.choice(_NAMES)
    return ScenarioSample(
        scenario="introduce",
        context=[_turn("partner", "Nice to meet you.")],
        gestures=("HELLO", "NAME"),
        target_response=f"Hello, my name is {name}.",
    )


#: General scenario pool — the ONLY source for the val split, so reserved
#: disambiguation pairs (below) can never collide with val keys.
GENERAL_TEMPLATES: list[TemplateFn] = [
    _tpl(
        "greeting",
        [(), (_turn("partner", "Welcome!"),), (_turn("partner", "Hey there."),),
         (_turn("partner", "Good morning."),)],
        [("HELLO",)],
        ["Hello!", "Hi there!", "Hello, good to see you."],
    ),
    _tpl(
        "farewell",
        [(), (_turn("partner", "See you soon."),), (_turn("partner", "Take care."),)],
        [("GOODBYE",)],
        ["Goodbye!", "See you later.", "Goodbye, take care."],
    ),
    _introduce,
    _tpl(
        "ask_name",
        [(_turn("partner", "I do not think we have met."),), ()],
        [("WHAT", "NAME")],
        ["What is your name?", "May I ask your name?"],
    ),
    _tpl(
        "water",
        [(), (_turn("partner", "Can I get you anything?"),)],
        [("WATER",)],
        ["Some water, please.", "Could I have some water?"],
    ),
    _tpl(
        "water_polite",
        [(_turn("partner", "What would you like to drink?"),)],
        [("PLEASE", "WATER")],
        ["Could I have some water, please?", "Water, please."],
    ),
    _tpl(
        "food",
        [(), (_turn("partner", "Are you hungry?"),)],
        [("FOOD",)],
        ["I would like something to eat.", "Could I get some food?"],
    ),
    _tpl(
        "bathroom",
        [(), (_turn("partner", "May I help you?"),)],
        [("BATHROOM",)],
        ["I need to use the bathroom."],
    ),
    _tpl(
        "want_bathroom",
        [(_turn("partner", "What do you need?"),)],
        [("WANT", "BATHROOM")],
        ["I need to go to the bathroom.", "I want to use the bathroom, please."],
    ),
    _tpl(
        "help",
        [(), (_turn("partner", "Are you okay?"),), (_turn("partner", "What is wrong?"),)],
        [("HELP",)],
        ["I need help.", "Can you help me?"],
    ),
    _tpl(
        "want_water",
        [(_turn("partner", "What would you like?",),), ()],
        [("WANT", "WATER")],
        ["I want some water.", "I would like a glass of water."],
    ),
    _tpl(
        "want_food",
        [(_turn("partner", "Are you hungry?",),), ()],
        [("WANT", "FOOD")],
        ["I would like some food.", "Could I get something to eat?"],
    ),
    _tpl(
        "need_bathroom",
        [(_turn("partner", "What is the matter?",),)],
        [("NEED", "BATHROOM")],
        ["I really need the bathroom.", "I have to use the bathroom now."],
    ),
    _tpl(
        "more_water",
        [(_turn("partner", "Your glass is empty.",),)],
        [("MORE", "WATER")],
        ["More water, please.", "Could I have more water?"],
    ),
    _tpl(
        "more_food",
        [(_turn("partner", "Would you like seconds?",),)],
        [("MORE", "FOOD")],
        ["I would like more food.", "More food, please."],
    ),
    _tpl(
        "sad_home",
        [(_turn("partner", "What is wrong?",),)],
        [("SAD", "HOME")],
        ["I am sad and I want to go home.", "I feel sad, please take me home."],
    ),
    _tpl(
        "doctor_call",
        [(_turn("partner", "How can I help?",),)],
        [("DOCTOR", "CALL")],
        ["Please call the doctor.", "Could you call my doctor?"],
    ),
    _tpl(
        "yes_more",
        [(_turn("partner", "Do you want another serving?",),)],
        [("YES", "MORE")],
        ["Yes, more please.", "Yes, I would like more."],
    ),
    _tpl(
        "no_stop",
        [(_turn("partner", "Should I keep going?",),)],
        [("NO", "STOP")],
        ["No, please stop now.", "No, stop right there."],
    ),
    _tpl(
        "thank_you_goodbye",
        [(_turn("partner", "See you around.",),)],
        [("THANK_YOU", "GOODBYE")],
        ["Thank you and goodbye.", "Thanks, goodbye for now."],
    ),
    _tpl(
        "where_water",
        [(_turn("partner", "What are you looking for?",),)],
        [("WHERE", "WATER")],
        ["Where is the water?", "Do you know where the water is?"],
    ),
    _tpl(
        "when_doctor",
        [(_turn("partner", "The doctor asked for you.",),)],
        [("WHEN", "DOCTOR")],
        ["When do I see the doctor?", "What time is my appointment?"],
    ),
    _tpl(
        "who_help",
        [(_turn("partner", "Someone can assist you.",),)],
        [("WHO", "HELP")],
        ["Who can help me?", "Who should I ask for help?"],
    ),
    _tpl(
        "happy_thank",
        [(_turn("partner", "Did you enjoy yourself?",),)],
        [("HAPPY", "THANK_YOU")],
        ["I am happy, thank you.", "I had a great time, thank you."],
    ),
    _tpl(
        "thirsty_water",
        [(_turn("partner", "You look dry.",),), ()],
        [("THIRSTY", "WATER")],
        ["I am thirsty, I want water.", "I am thirsty, could I have water?"],
    ),
    _tpl(
        "need_help",
        [(_turn("partner", "Do you need anything?"),)],
        [("NEED", "HELP")],
        ["I really need your help.", "I need some help, please."],
    ),
    _tpl(
        "emergency",
        [(), (_turn("partner", "What happened?"),)],
        [("EMERGENCY",)],
        ["This is an emergency.", "It is an emergency!"],
    ),
    _tpl(
        "emergency_call",
        [(_turn("partner", "Tell me what you need."),)],
        [("EMERGENCY", "CALL", "HELP")],
        ["It is an emergency, please call for help.", "Please call for help right now."],
    ),
    _tpl(
        "call",
        [(), (_turn("partner", "Is there anything I can do?"),)],
        [("CALL",)],
        ["Please make a call.", "Could you call someone for me?"],
    ),
    _tpl(
        "stop",
        [(), (_turn("partner", "Is this too loud?"),)],
        [("STOP",)],
        ["Please stop.", "Stop, please."],
    ),
    _tpl(
        "wait",
        [(), (_turn("partner", "Ready to go?"),)],
        [("WAIT",)],
        ["Wait a moment, please.", "Please wait for me."],
    ),
    _tpl(
        "thank_you",
        [(_turn("partner", "Here you go."),), (_turn("partner", "Of course."),), ()],
        [("THANK_YOU",)],
        ["Thank you.", "Thank you so much."],
    ),
    _tpl(
        "sorry",
        [(), (_turn("partner", "I did not mean to upset you."),)],
        [("SORRY",)],
        ["I am sorry.", "I am really sorry about that."],
    ),
    _tpl(
        "pain",
        [(), (_turn("partner", "You look uncomfortable."),),
         (_turn("partner", "How are you feeling?"),)],
        [("PAIN",)],
        ["It hurts.", "I am in pain.", "I am in a lot of pain."],
    ),
    _tpl(
        "pain_doctor",
        [(_turn("partner", "Should we see someone?"),)],
        [("PAIN", "DOCTOR")],
        ["I am in pain and I need a doctor.",
         "It hurts a lot, I should see a doctor."],
    ),
    _tpl(
        "tired",
        [(), (_turn("partner", "How was your night?"),)],
        [("TIRED",)],
        ["I am feeling tired.", "I did not sleep well, I am tired."],
    ),
    _tpl(
        "hungry",
        [(), (_turn("partner", "Is everything okay?"),)],
        [("HUNGRY",)],
        ["I am hungry.", "I am getting hungry."],
    ),
    _tpl(
        "thirsty",
        [(), (_turn("partner", "How can I help?"),)],
        [("THIRSTY",)],
        ["I am thirsty.", "I am so thirsty."],
    ),
    _tpl(
        "sad",
        [(), (_turn("partner", "You seem quiet today."),)],
        [("SAD",)],
        ["I feel sad.", "I am feeling sad today."],
    ),
    _tpl(
        "happy",
        [(), (_turn("partner", "How is everything going?"),)],
        [("HAPPY",)],
        ["I am happy.", "I am really happy right now."],
    ),
    _tpl(
        "yes_accept",
        [(_turn("partner", "Would you like some tea?"),),
         (_turn("partner", "Want me to continue?"),)],
        [("YES",)],
        ["Yes, please.", "Yes, that would be great."],
    ),
    _tpl(
        "no_decline",
        [(_turn("partner", "Can I get you coffee?"),),
         (_turn("partner", "Would you like another one?"),)],
        [("NO",)],
        ["No, thank you.", "No thanks, not right now."],
    ),
    _tpl(
        "more_offer",
        [(), (_turn("partner", "Do you want another piece?"),),
         (_turn("partner", "Can I offer you more?"),)],
        [("MORE",)],
        ["Yes, more please.", "More, thank you."],
    ),
    _tpl(
        "finished",
        [(), (_turn("partner", "Would you like dessert?"),),
         (_turn("partner", "More coffee?"),)],
        [("FINISHED",)],
        ["I am all done.", "No thanks, I am finished."],
    ),
    _tpl(
        "like",
        [(_turn("partner", "What do you think of this?"),)],
        [("LIKE",)],
        ["I like it.", "I really like this."],
    ),
    _tpl(
        "dont_like",
        [(_turn("partner", "Is this okay?"),), (_turn("partner", "Do you like the soup?"),)],
        [("DONT_LIKE",)],
        ["I do not like that.", "I do not care for this."],
    ),
    _tpl(
        "good_feedback",
        [(_turn("partner", "How does it look?"),),
         (_turn("partner", "Is this what you wanted?"),)],
        [("GOOD",)],
        ["That looks good.", "Yes, this is good."],
    ),
    _tpl(
        "bad_feedback",
        [(_turn("partner", "How did it go?"),),
         (_turn("partner", "What is the news?"),)],
        [("BAD",)],
        ["That is bad.", "That is bad news."],
    ),
    _tpl(
        "home",
        [(), (_turn("partner", "Where do you want to go?"),)],
        [("HOME",)],
        ["I want to go home."],
    ),
    _tpl(
        "want_home",
        [(_turn("partner", "Is there anything you need?"),)],
        [("WANT", "HOME")],
        ["I would like to go home now."],
    ),
    _tpl(
        "work",
        [(), (_turn("partner", "What is your plan?"),)],
        [("WORK",)],
        ["I have to go to work."],
    ),
    _tpl(
        "school",
        [(), (_turn("partner", "What are you doing today?"),)],
        [("SCHOOL",)],
        ["I need to get to school.", "I am heading to school."],
    ),
    _tpl(
        "doctor",
        [(_turn("partner", "You look unwell."),)],
        [("DOCTOR",)],
        ["I need to see a doctor."],
    ),
    _tpl(
        "where_bathroom",
        [(), (_turn("partner", "Can I help you find something?"),)],
        [("WHERE", "BATHROOM")],
        ["Where is the bathroom?", "Could you tell me where the bathroom is?"],
    ),
    _tpl(
        "when_event",
        [(_turn("partner", "The appointment is booked."),),
         (_turn("partner", "The party is soon."),)],
        [("WHEN",)],
        ["When is it?", "What time does it start?"],
    ),
    _tpl(
        "who_is",
        [(_turn("partner", "Someone is waiting for you."),)],
        [("WHO",)],
        ["Who is it?", "Who is waiting?"],
    ),
    _tpl(
        "how_are_you",
        [(_turn("partner", "Hello there."),), ()],
        [("HOW",)],
        ["How are you?", "How is your day going?"],
    ),
    _tpl(
        "understand",
        [(_turn("partner", "Do you follow me?"),), ()],
        [("UNDERSTAND",)],
        ["I understand.", "Yes, I understand."],
    ),
    _tpl(
        "greeting_how",
        [(_turn("partner", "Good morning!"),)],
        [("HELLO", "HOW")],
        ["Hello, how are you?", "Hi, how are you doing today?"],
    ),
    _tpl(
        "hungry_food",
        [(), (_turn("partner", "What do you need?"),)],
        [("HUNGRY", "WANT", "FOOD")],
        ["I am hungry, I would like some food.", "Could I get food, I am hungry?"],
    ),
    _tpl(
        "tired_home",
        [(), (_turn("partner", "Anything else?"),)],
        [("TIRED", "WANT", "HOME")],
        ["I am tired, I would like to go home."],
    ),
    _tpl(
        "thirst_water_multi",
        [(_turn("partner", "Are you thirsty?"), _turn("user", "A little."),
          _turn("partner", "What would you like?"))],
        [("THIRSTY", "WATER")],
        ["I am thirsty, could I get some water?"],
    ),
    _tpl(
        "pain_treatment_multi",
        [(_turn("partner", "Does it still hurt?"), _turn("user", "A little."),
          _turn("partner", "Should we see a doctor?"))],
        [("PAIN", "DOCTOR")],
        ["It still hurts, I would like to see a doctor."],
    ),
    _tpl(
        "yes_help_multi",
        [(_turn("partner", "Can I do anything?"), _turn("user", "I am not sure."),
          _turn("partner", "Just say the word."))],
        [("YES", "HELP")],
        ["Yes, I need your help."],
    ),
    _tpl(
        "water_thanks_multi",
        [(_turn("partner", "Here is the water."), _turn("user", "Thank you."),
          _turn("partner", "You are welcome."))],
        [("WATER",)],
        ["Thank you for the water."],
    ),
]

#: Fingerspelling scenarios — core sign(s) + one coalesced ``SPELL:`` token
#: (``SPELL:F-A-I-Z``), mirroring exactly what ``UtteranceAccumulator``
#: emits for consecutive letter glosses. Train-only by construction: val
#: draws exclusively from :data:`GENERAL_TEMPLATES`, so these rows can
#: never collide with val keys and the SLM still sees plenty of spelled
#: names / places / orders / OOV items in the majority split. Spelled
#: words appear in natural title case (names/places) or lowercase
#: (drinks/foods/items) in the spoken target — never ALL-CAPS, so the
#: ``_ALL_CAPS_WORD_RE`` leakage check in ``verify_stageB2.py`` stays
#: satisfied.
SPELL_TEMPLATES: list[TemplateFn] = [
    _spell_tpl(
        "spell_introduce",
        (_turn("partner", "Nice to meet you."),),
        ("HELLO", "NAME"),
        SPELL_NAMES,
        lambda w: (f"Hello, my name is {_spelled_name(w)}.",
                   f"Hello, I am {_spelled_name(w)}.",
                   f"My name is {_spelled_name(w)}."),
    ),
    _spell_tpl(
        "spell_name_morning",
        (_turn("partner", "Good morning!"),),
        ("HELLO",),
        SPELL_NAMES,
        lambda w: (f"Hello, my name is {_spelled_name(w)}.",
                   f"Hello, I am {_spelled_name(w)}."),
    ),
    _spell_tpl(
        "spell_name_ask",
        (_turn("partner", "What is your name?"),),
        ("NAME",),
        SPELL_NAMES,
        lambda w: (f"My name is {_spelled_name(w)}.",
                   f"I am {_spelled_name(w)}."),
    ),
    _spell_tpl(
        "spell_city_go",
        (_turn("partner", "Where do you want to go?"),),
        ("WANT",),
        SPELL_CITIES,
        lambda w: (f"I want to go to {_spelled_name(w)}.",
                   f"Can we go to {_spelled_name(w)}?",
                   f"I would like to go to {_spelled_name(w)}."),
    ),
    _spell_tpl(
        "spell_city_find",
        (_turn("partner", "Can I help you find something?"),),
        ("WHERE",),
        SPELL_CITIES,
        lambda w: (f"Where is {_spelled_name(w)}?",
                   f"I am looking for {_spelled_name(w)}."),
    ),
    _spell_tpl(
        "spell_drink_order",
        (_turn("partner", "What would you like to drink?"),),
        ("PLEASE",),
        SPELL_DRINKS,
        lambda w: (f"Could I have a {_spelled_common(w)}, please?",
                   f"A {_spelled_common(w)}, please."),
    ),
    _spell_tpl(
        "spell_drink_want",
        (_turn("partner", "What can I get for you?"),),
        ("WANT",),
        SPELL_DRINKS,
        lambda w: (f"I would like a {_spelled_common(w)}.",
                   f"I want a {_spelled_common(w)}."),
    ),
    _spell_tpl(
        "spell_food_order",
        (_turn("partner", "What would you like to eat?"),),
        ("PLEASE",),
        SPELL_FOOD,
        lambda w: (f"I would like a {_spelled_common(w)}, please.",
                   f"Could I get a {_spelled_common(w)}?"),
    ),
    _spell_tpl(
        "spell_food_hungry",
        (_turn("partner", "Are you hungry?"),),
        ("WANT", "FOOD"),
        SPELL_FOOD,
        lambda w: (f"I am hungry, I would like a {_spelled_common(w)}.",
                   f"I want a {_spelled_common(w)}, please."),
    ),
    _spell_tpl(
        "spell_item_need",
        (_turn("partner", "What do you need?"),),
        ("NEED",),
        SPELL_ITEMS,
        lambda w: (f"I need a {_spelled_common(w)}.",
                   f"Could I have a {_spelled_common(w)}?"),
    ),
    _spell_tpl(
        "spell_item_want",
        (_turn("partner", "Can I get you anything?"),),
        ("WANT",),
        SPELL_ITEMS,
        lambda w: (f"I would like a {_spelled_common(w)}.",
                   f"Could I get a {_spelled_common(w)}?"),
    ),
]

#: Same-gloss, different-context pair (A/B) → guaranteed train rows. Val
#: never samples these (it draws from :data:`GENERAL_TEMPLATES` only), so
#: the pairs are always present in train and always disjoint from val.
DISAMBIGUATION_PAIRS: tuple[DisambiguationPair, ...] = (
    DisambiguationPair(
        name="good",
        gestures=("GOOD",),
        context_a=[_turn("partner", "How does the food taste?")],
        target_a="The food is good.",
        context_b=[_turn("partner", "How was your day at school?")],
        target_b="My day was good, thanks for asking.",
    ),
    DisambiguationPair(
        name="more",
        gestures=("MORE",),
        context_a=[_turn("partner", "Would you like more water?")],
        target_a="Yes, I would like more, please.",
        context_b=[_turn("partner", "Have you finished your meal?")],
        target_b="No, I would still like more food.",
    ),
    DisambiguationPair(
        name="finished",
        gestures=("FINISHED",),
        context_a=[_turn("partner", "Can I get you anything else?")],
        target_a="No thanks, I am finished.",
        context_b=[_turn("partner", "Are you ready to go?")],
        target_b="Yes, I am finished here.",
    ),
    DisambiguationPair(
        name="water",
        gestures=("WATER",),
        context_a=[_turn("partner", "What would you like to drink?")],
        target_a="I would like some water, please.",
        context_b=[_turn("partner", "What happened?")],
        target_b="I spilled water on the table.",
    ),
    DisambiguationPair(
        name="pain",
        gestures=("PAIN",),
        context_a=[_turn("partner", "Where does it hurt?")],
        target_a="It hurts a lot, please be gentle.",
        context_b=[_turn("partner", "Is the medicine helping?")],
        target_b="The pain is much better now, thank you.",
    ),
    DisambiguationPair(
        name="stop",
        gestures=("STOP",),
        context_a=[_turn("partner", "Should I keep going?")],
        target_a="No, please stop.",
        context_b=[_turn("partner", "Do you want me to stop?")],
        target_b="Yes, please stop.",
    ),
)

def _pair_tpl(pair: DisambiguationPair) -> TemplateFn:
    """Pool template keeping each pair's context/target coupled."""
    def gen(rng: random.Random) -> ScenarioSample:
        use_a = rng.random() < 0.5
        ctx = pair.context_a if use_a else pair.context_b
        return ScenarioSample(
            scenario=f"disambiguation_{pair.name}",
            context=[dict(t) for t in ctx],
            gestures=pair.gestures,
            target_response=pair.target_a if use_a else pair.target_b,
        )

    return gen


#: Full train pool = general scenarios + the same-gloss pairs (extra
#: variety) + fingerspelling scenarios (train-only, see
#: :data:`SPELL_TEMPLATES`); val uses :data:`GENERAL_TEMPLATES` alone for
#: guaranteed train/val disjointness of the reserved pairs and all
#: spelled rows.
_TRAIN_POOL: list[TemplateFn] = (
    list(GENERAL_TEMPLATES)
    + [_pair_tpl(pair) for pair in DISAMBIGUATION_PAIRS]
    + list(SPELL_TEMPLATES)
)


# -- record construction ---------------------------------------------------


def _sample_key(sample: ScenarioSample) -> tuple[Any, ...]:
    """Exact ``(context, clean_gestures, target)`` key used for splits."""
    ctx = tuple((t["speaker"], t["text"]) for t in sample.context)
    return (ctx, tuple(sample.gestures), SLMOutput(text=sample.target_response).text)


def _row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    ctx = tuple((t["speaker"], t["text"]) for t in row["payload"]["context"])
    return (ctx, tuple(row["clean_gestures"]), row["target_response"])


def _make_row(
    split: str,
    index: int,
    sample: ScenarioSample,
    injector: NoiseInjector,
) -> dict[str, Any]:
    """Build one fully validated SFT record (clean tokens → maybe corrupt)."""
    tokens = [
        GestureToken(
            gloss=g,
            conf=round(injector.rng.uniform(CLEAN_CONF_MIN, CLEAN_CONF_MAX), 2),
        )
        for g in sample.gestures
    ]
    tokens = injector.attach_emg_grips(tokens, p_attach=EMG_ATTACH_PROB)
    _, tokens, ops = injector.maybe_corrupt(sample.context, tokens, sample.target_response)

    context = [
        ContextTurn(
            speaker=cast(Literal["partner", "user"], t["speaker"]),
            text=t["text"],
        )
        for t in sample.context
    ]
    payload = SLMInputPayload(context=context, gestures=tokens)
    payload_json = payload.model_dump(mode="json", exclude_none=True)
    SLMInputPayload.model_validate(payload_json)  # round-trip proof

    target = SLMOutput(text=sample.target_response).text
    chatml = payload.to_chatml(target_response=target, disable_thinking_prefill=True)

    return {
        "example_id": f"{split}_{index:06d}",
        "scenario": sample.scenario,
        "is_noisy": bool(ops),
        "noise_ops": list(ops),
        "clean_gestures": list(sample.gestures),
        "payload": payload_json,
        "target_response": target,
        "chatml": chatml,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            )


# -- public generation entry point ------------------------------------------


def generate_dataset(
    *,
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
    train_size: int = DEFAULT_TRAIN_SIZE,
    val_size: int = DEFAULT_VAL_SIZE,
    noise_rate: float = DEFAULT_NOISE_RATE,
) -> dict[str, Any]:
    """Generate ``train.jsonl`` / ``val.jsonl`` / ``dataset_report.json``.

    Deterministic for a fixed ``seed``; train/val are key-disjoint by
    construction. Returns the report dict (also written to disk).
    """
    if not (MIN_NOISE_RATE <= noise_rate <= MAX_NOISE_RATE):
        raise ValueError(
            f"noise_rate must be within [{MIN_NOISE_RATE}, {MAX_NOISE_RATE}], "
            f"got {noise_rate}"
        )
    if not (2000 <= train_size <= 4000):
        raise ValueError(f"train_size must be in [2000, 4000], got {train_size}")
    if val_size != DEFAULT_VAL_SIZE:
        raise ValueError(f"val_size is locked at {DEFAULT_VAL_SIZE}, got {val_size}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    master = random.Random(seed)
    val_seed = master.randrange(1 << 31)
    train_seed = master.randrange(1 << 31)
    val_noise_seed = master.randrange(1 << 31)
    train_noise_seed = master.randrange(1 << 31)

    # -- validation split (locked; general pool only) --------------------
    val_rng = random.Random(val_seed)
    val_injector = NoiseInjector(seed=val_noise_seed, target_rate=noise_rate)
    val_rows: list[dict[str, Any]] = []
    for i in range(val_size):
        sample = val_rng.choice(GENERAL_TEMPLATES)(val_rng)
        val_rows.append(_make_row("val", i, sample, val_injector))
    val_keys = {_row_key(r) for r in val_rows}

    # -- train split: reserved disambiguation pairs first ----------------
    train_rng = random.Random(train_seed)
    train_injector = NoiseInjector(seed=train_noise_seed, target_rate=noise_rate)
    train_rows: list[dict[str, Any]] = []
    for pair in DISAMBIGUATION_PAIRS:
        for ctx, target in (
            (pair.context_a, pair.target_a),
            (pair.context_b, pair.target_b),
        ):
            train_rows.append(
                _make_row(
                    "train",
                    len(train_rows),
                    ScenarioSample(
                        scenario=f"disambiguation_{pair.name}",
                        context=[dict(t) for t in ctx],
                        gestures=pair.gestures,
                        target_response=target,
                    ),
                    train_injector,
                )
            )

    # -- then pool sampling with rejection against val keys --------------
    budget = (train_size - len(train_rows)) * _MAX_RETRY_ATTEMPTS
    skipped = 0
    while len(train_rows) < train_size:
        budget -= 1
        if budget <= 0:
            raise RuntimeError(
                "train/val collision budget exhausted; widen the scenario pool"
            )
        sample = train_rng.choice(_TRAIN_POOL)(train_rng)
        if _sample_key(sample) in val_keys:
            skipped += 1
            continue
        train_rows.append(
            _make_row("train", len(train_rows), sample, train_injector)
        )

    # -- write artifacts ---------------------------------------------------
    train_path = out / "train.jsonl"
    val_path = out / "val.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(val_path, val_rows)

    report = {
        "seed": int(seed),
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "noise_rate": float(noise_rate),
        "noise_window": [MIN_NOISE_RATE, MAX_NOISE_RATE],
        "train_corrupted": train_injector.corrupted,
        "train_corrupted_fraction": round(train_injector.corrupted_fraction, 4),
        "train_op_counts": dict(train_injector.op_counts),
        "val_corrupted": val_injector.corrupted,
        "val_corrupted_fraction": round(val_injector.corrupted_fraction, 4),
        "val_op_counts": dict(val_injector.op_counts),
        "skipped_collisions": skipped,
    }
    with (out / "dataset_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return report


# -- CLI ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic train/val JSONL for the Translator SLM."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-size", type=int, default=DEFAULT_TRAIN_SIZE)
    parser.add_argument("--val-size", type=int, default=DEFAULT_VAL_SIZE)
    parser.add_argument("--noise-rate", type=float, default=DEFAULT_NOISE_RATE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    if not (MIN_NOISE_RATE <= args.noise_rate <= MAX_NOISE_RATE):
        parser.error(
            f"--noise-rate must be within [{MIN_NOISE_RATE}, {MAX_NOISE_RATE}], "
            f"got {args.noise_rate}"
        )
    if not (2000 <= args.train_size <= 4000):
        parser.error(f"--train-size must be in [2000, 4000], got {args.train_size}")
    if args.val_size != DEFAULT_VAL_SIZE:
        parser.error(f"--val-size is locked at {DEFAULT_VAL_SIZE}, got {args.val_size}")

    report = generate_dataset(
        out_dir=args.outdir,
        seed=args.seed,
        train_size=args.train_size,
        val_size=args.val_size,
        noise_rate=args.noise_rate,
    )
    print(
        f"wrote train.jsonl ({report['train_size']} rows) and "
        f"val.jsonl ({report['val_size']} rows) to {args.outdir}"
    )
    print(
        f"train corrupted fraction: {report['train_corrupted_fraction']:.4f} "
        f"(window [{MIN_NOISE_RATE}, {MAX_NOISE_RATE}])"
    )
    print(f"train op counts: {report['train_op_counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
