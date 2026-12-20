"""Dataclasses for the ePCR categories, after the JSON templates in templates/.

Each vital sign and each demographic is its own dataclass (BloodPressure, GCS, Age,
Sex, ...), holding only its own fields and checking its own rules in __post_init__,
so an invalid one can't be built at all. An item's "entity" picks its class
(VITAL_SIGNS, DEMOGRAPHICS); from_dict() turns the model's JSON into the class,
converting what it can ("111" -> 111, "M" -> "male") and raising ValidationError
otherwise. Demographics is one record with a field per demographic. Medical
history items all have the same fields, so they share one class, MedicalHistory,
as the patient's current condition (its injuries and symptoms, all one kind)
shares PatientCondition and the mechanism of injury has MechanismOfInjury.

For the extraction service, validate(category, reply) checks a category of the
model's reply and gives it back in the templates' format, keeping the valid items
and reporting the rest.

The JSON is as in the templates: {"entity", <fields>, "quotes"},
each quote a {"text", "time"} object, and every quote has its time. The model only
returns quote text (a quote may be a plain string), so parse() and validate() take
time_of(text), which gives a quote's time, or None when it can't be found in the
transcript. Every quote of the reply is looked up that way, and a time the model gives
with one is ignored, so a quote's time is always when its words were said. A quote not
found is dropped and reported, and an item left with no quote is invalid.

    state, errors = validate("vital_signs", reply["vital_signs"], time_of)
"""

import re
from dataclasses import MISSING, dataclass, fields
from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Literal, Optional, TypeVar, Union, get_args,
                    get_type_hints, overload)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

Number = Union[int, float]
_T = TypeVar("_T", bound="DataclassInstance")


class ValidationError(ValueError):
    """An item of the model's reply doesn't fit its dataclass."""


class QuoteNotFound(ValidationError):
    """A quote has no time and can't be found in the transcript; the quote is dropped,
    not its item."""


TimeOf = Callable[[str], Optional[float]]


# --- reading the model's JSON ----------------------------------------------------

# A number, optionally followed by its unit: "111", "37.5", "80 kg", "35.2°C", "18 cmH2O".
# A unit starts with a letter, %, ° or µ, so "140/89" is not 140 in "/89".
_NUMBER = re.compile(r"\s*([-+]?\d+(?:\.\d+)?)\s*((?:[^\W\d_]|[%°µ]).*?)?\s*")


@overload
def _text(d: dict, key: str, required: Literal[True] = True) -> str: ...
@overload
def _text(d: dict, key: str, required: bool) -> Optional[str]: ...
def _text(d: dict, key: str, required: bool = True) -> Optional[str]:
    v = d.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        if required:
            raise ValidationError(f"{key!r} is missing")
        return None
    if not isinstance(v, str):
        raise ValidationError(f"{key!r} must be text, got {v!r}")
    return v.strip()


def _number(d: dict, key: str, required: bool = True) -> tuple[Optional[Number], Optional[str]]:
    """(number, unit) of d[key]: a number, or text that is a number optionally followed by its
    unit ("111" -> (111, None), "80 kg" -> (80, "kg")); bools aren't numbers."""
    v = d.get(key)
    if v is None or v == "":
        if required:
            raise ValidationError(f"{key!r} is missing")
        return None, None
    unit = None
    if isinstance(v, str) and (m := _NUMBER.fullmatch(v)):
        v = float(m[1]) if "." in m[1] else int(m[1])
        unit = m[2]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValidationError(f"{key!r} must be a number, got {v!r}")
    return v, unit


def _quotes(d: dict, time_of: Optional[TimeOf]) -> list["Quote"]:
    """The item's quotes, each timed; a quote that can't be found is left out (the item's
    own check then fails if none is left)."""
    v = d.get("quotes")
    if not isinstance(v, list):
        raise ValidationError(f"'quotes' must be a list, got {v!r}")
    quotes: list[Quote] = []
    for q in v:
        try:
            quotes.append(Quote.from_dict(q, time_of))
        except QuoteNotFound:
            continue
    return quotes


def _dict(d: Any) -> dict:
    if not isinstance(d, dict):
        raise ValidationError(f"item must be an object, got {d!r}")
    return d


def _entity_name(d: dict) -> str:
    """An item's entity, normalized: "Heart rate" -> "heart_rate"."""
    return re.sub(r"[\s-]+", "_", _text(d, "entity").lower())


def _from_dict(cls: type[_T], d: Any, time_of: Optional[TimeOf] = None) -> _T:
    """Builds dataclass cls from the model's JSON, reading each field by its type: quotes,
    numbers and text. A vital sign's or demographic's entity is its class (ENTITY), not a
    field; keys cls doesn't have are ignored. Quotes are timed with time_of (see Quote).
    __post_init__ then checks the values.

    A number given with its unit ("80 kg") is split: the unit goes in the number's own unit
    field, <field>_unit (a medication's dose_unit, rate_unit), or else in the class's unit
    field, unless that unit is given and is the same. Two different units, or a unit on a
    number with no unit field (GCS), is an error.
    """
    d = _dict(d)
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unit_fields = {n for n in names if n == "unit" or n.endswith("_unit")}
    units = {n: _text(d, n, False) for n in unit_fields}  # set below, from the JSON or the numbers
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        required = f.default is MISSING and f.default_factory is MISSING
        types = set(get_args(hints[f.name])) - {type(None)} or {hints[f.name]}
        if f.name == "quotes":
            kwargs["quotes"] = _quotes(d, time_of)
            continue
        if f.name in unit_fields:
            continue
        v: Union[Number, str, None]
        if types <= {int, float}:
            v, stated = _number(d, f.name, required)
            if stated is not None:
                target = f"{f.name}_unit" if f"{f.name}_unit" in names else "unit" if "unit" in names else None
                if target is None:
                    raise ValidationError(f"{f.name!r} must be a number, got {d[f.name]!r}")
                given = units[target]
                if given is not None and stated.lower() != given.lower():
                    raise ValidationError(f"{f.name!r} is in {stated!r}, but {target} is {given!r}")
                units[target] = given or stated
        else:
            v = _text(d, f.name, required)
        if v is not None:
            kwargs[f.name] = v
    kwargs.update({n: u for n, u in units.items() if u is not None})
    return cls(**kwargs)


# --- writing the templates' JSON ----------------------------------------------------

def _to_dict(obj: Any) -> dict:
    """A dataclass as in the templates: its entity, then its fields in order; fields that are
    None are left out."""
    out: dict[str, Any] = {"entity": obj.ENTITY} if hasattr(obj, "ENTITY") else {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        if f.name == "quotes":
            v = [{"text": q.text, "time": q.time} for q in v]
        if v is not None:
            out[f.name] = v
    return out


# --- checks, for __post_init__ ---------------------------------------------------------

def _check_quotes(obj: Any) -> None:
    if not obj.quotes:
        raise ValidationError("'quotes' is empty")


TIMINGS = ("earlier",)  # a vital sign reading's timing, besides None (taken now)
# Other words for a timing, taken as it ("current" and "now" mean None).
TIMING_NAMES: dict[str, Optional[str]] = {"current": None, "now": None, "earlier": "earlier", "past": "earlier",
                                          "previous": "earlier", "initial": "earlier", "before": "earlier"}


def _check_timing(obj: Any) -> None:
    """A vital sign's timing is None (taken now) or one of TIMINGS; other words for one are taken as it."""
    if obj.timing is None:
        return
    timing = str(obj.timing).strip().lower()
    if timing not in TIMING_NAMES:
        raise ValidationError(f"timing {obj.timing!r} is not one of current, {', '.join(TIMINGS)}")
    obj.timing = TIMING_NAMES[timing]


def _check_range(obj: Any, name: str, low: Optional[Number] = None, high: Optional[Number] = None,
                 whole: bool = False) -> None:
    """Field name, when set, lies in [low, high] (and is a whole number if whole; it is then
    stored as an int)."""
    v = getattr(obj, name)
    if v is None:
        return
    if whole:
        if v != int(v):
            raise ValidationError(f"{name} must be a whole number, got {v!r}")
        setattr(obj, name, v := int(v))
    if (low is not None and v < low) or (high is not None and v > high):
        bounds = f"from {low} to {high}" if high is not None else f"at least {low}"
        raise ValidationError(f"{getattr(obj, 'ENTITY', name)} {name} must be {bounds}, got {v!r}")


# --- quotes ------------------------------------------------------------------------------

@dataclass
class Quote:
    """An utterance, word for word, and when it was said (seconds into the session)."""

    text: str
    time: float

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValidationError("quote text is missing")
        if isinstance(self.time, bool) or not isinstance(self.time, (int, float)):
            raise ValidationError(f"quote time must be a number, got {self.time!r}")
        self.time = float(self.time)

    @classmethod
    def from_dict(cls, d: Union[str, dict], time_of: Optional[TimeOf] = None) -> "Quote":
        """A quote from its text (a string, or {"text"}) or from {"text", "time"}.

        With time_of (checking the model's reply), the text is looked up in the transcript and
        its time is the one time_of gives, whatever time came with it: QuoteNotFound when it
        isn't there. Without time_of (a record already saved), the time that came with it is
        kept: ValidationError when there is none."""
        if isinstance(d, str):
            d = {"text": d}
        d = _dict(d)
        text = _text(d, "text")
        if time_of is not None:
            t = time_of(text)
            if t is None:
                raise QuoteNotFound(f"quote not found in the transcript: {text!r}")
            return cls(text=text, time=t)
        if d.get("time") is None:
            raise ValidationError(f"quote {text!r} has no time")
        return cls(text=text, time=d["time"])


# --- vital signs: one class per vital sign -------------------------------------------------
# kw_only, so the required quotes can come last, after the optional fields, as in the templates.
# Each has timing: None for a reading taken now (as it is stated), or "earlier" for one the
# transcript says was taken before ("initial BP was 188/111", "improved from 91%"); its quotes'
# times are when it was said, not when it was taken (see _check_timing).

@dataclass(kw_only=True)
class BloodPressure:
    ENTITY: ClassVar[str] = "blood_pressure"

    systolic: Number
    diastolic: Number
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "diastolic", 1)
        if self.systolic <= self.diastolic:
            raise ValidationError(f"systolic {self.systolic} is not above diastolic {self.diastolic}")

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "BloodPressure":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class MeanArterialPressure:
    ENTITY: ClassVar[str] = "map"

    value: Number
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 1)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "MeanArterialPressure":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class HeartRate:
    ENTITY: ClassVar[str] = "heart_rate"

    value: Number
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 0)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "HeartRate":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class Saturation:
    ENTITY: ClassVar[str] = "saturation"

    value: Number  # percent
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 0, 100)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Saturation":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class RespiratoryRate:
    ENTITY: ClassVar[str] = "respiratory_rate"

    value: Number
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 0)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "RespiratoryRate":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class EndTidalCO2:
    ENTITY: ClassVar[str] = "end_tidal_co2"

    value: Number
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 0)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "EndTidalCO2":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class PeakPressure:
    ENTITY: ClassVar[str] = "peak_pressure"

    value: Number
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 0)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "PeakPressure":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class Temperature:
    ENTITY: ClassVar[str] = "temperature"

    value: Number  # °C or °F, as stated
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 1)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Temperature":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class GCS:
    """The total (value, 3-15), and the eye (1-4), verbal (1-5) and motor (1-6) scores when
    stated; when all three are, they add up to the total."""

    ENTITY: ClassVar[str] = "gcs"

    value: int
    eye: Optional[int] = None
    verbal: Optional[int] = None
    motor: Optional[int] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 3, 15, whole=True)
        _check_range(self, "eye", 1, 4, whole=True)
        _check_range(self, "verbal", 1, 5, whole=True)
        _check_range(self, "motor", 1, 6, whole=True)
        eye, verbal, motor = self.eye, self.verbal, self.motor
        if eye is not None and verbal is not None and motor is not None and eye + verbal + motor != self.value:
            raise ValidationError(f"GCS parts add up to {eye + verbal + motor}, not {self.value}")

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "GCS":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class Glucose:
    ENTITY: ClassVar[str] = "glucose"

    value: Number  # mmol/L or mg/dL, as stated
    unit: Optional[str] = None
    timing: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_timing(self)
        _check_range(self, "value", 0)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Glucose":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


VitalSign = Union[BloodPressure, MeanArterialPressure, HeartRate, Saturation, RespiratoryRate,
                  EndTidalCO2, PeakPressure, Temperature, GCS, Glucose]
VITAL_SIGNS: dict[str, type] = {cls.ENTITY: cls for cls in get_args(VitalSign)}


# --- demographics: one class per demographic, and one record of them -------------------------

@dataclass(kw_only=True)
class Age:
    ENTITY: ClassVar[str] = "age"

    value: Number  # years, unless unit says otherwise
    unit: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_range(self, "value", 0, 130)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Age":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class Sex:
    ENTITY: ClassVar[str] = "sex"
    SEXES: ClassVar[dict[str, str]] = {"male": "male", "m": "male", "man": "male",
                                       "female": "female", "f": "female", "woman": "female"}

    value: str  # "male" or "female"
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        sex = self.SEXES.get(str(self.value).strip().lower())
        if sex is None:
            raise ValidationError(f"sex must be male or female, got {self.value!r}")
        self.value = sex

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Sex":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class Weight:
    ENTITY: ClassVar[str] = "weight"

    value: Number
    unit: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_range(self, "value", 0.1)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Weight":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class Height:
    ENTITY: ClassVar[str] = "height"

    value: Number
    unit: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        _check_quotes(self)
        _check_range(self, "value", 0.1)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Height":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class Demographics:
    """The patient's demographics, one field per demographic.

    In JSON it is the templates' list of items, in field order; a demographic stated twice
    keeps the later statement.
    """

    age: Optional[Age] = None
    sex: Optional[Sex] = None
    weight: Optional[Weight] = None
    height: Optional[Height] = None

    @classmethod
    def from_list(cls, reply: Any, time_of: Optional[TimeOf] = None) -> tuple["Demographics", list[str]]:
        """The record of a list of items, and one error per item that isn't valid."""
        record, errors = cls(), []
        for i, d in enumerate(reply if isinstance(reply, list) else []):
            try:
                item = _parse_item(DEMOGRAPHICS, d, time_of)
            except ValidationError as e:
                errors.append(f"demographics[{i}]: {e}")
                continue
            setattr(record, item.ENTITY, item)
        if not isinstance(reply, list):
            errors.append(f"demographics: must be a list, got {type(reply).__name__}")
        return record, errors

    def to_list(self) -> list[dict]:
        return [v.to_dict() for f in fields(self) if (v := getattr(self, f.name)) is not None]


DEMOGRAPHICS: dict[str, type] = {cls.ENTITY: cls for cls in (Age, Sex, Weight, Height)}


# --- medical history and mechanism of injury ------------------------------------------------

@dataclass(kw_only=True)
class MedicalHistory:
    """One item of a person's history: its kind (entity: a baseline condition, a clinical
    syndrome such as a disease, disorder or injury; a prior symptom, one that began before the
    incident, long-standing or recent, a current one being a PatientCondition; a surgery, a home
    medication, an allergy or substance use), whose it is (member: the patient, or a relative for
    family history; "patient" when not given), and its name (value: the syndrome, symptom,
    surgery, medication, allergen or substance, e.g. "penicillin", "heart attack"). member is
    whose history it is, never who gave it: "his wife says he's diabetic" is the patient's. The
    kinds have the same fields, so they share this class. The ENTITIES must match
    medical_history.entities in prompts/_shared.yaml."""

    ENTITIES: ClassVar[tuple[str, ...]] = ("baseline_condition", "prior_symptom", "surgery", "medication",
                                           "allergy", "substance_use")
    MEMBERS: ClassVar[tuple[str, ...]] = ("patient", "mother", "father", "sibling", "child", "grandparent",
                                          "other_relative")
    # Other words for a member, taken as it.
    MEMBER_NAMES: ClassVar[dict[str, str]] = {
        "self": "patient", "mom": "mother", "mum": "mother", "dad": "father",
        "brother": "sibling", "sister": "sibling", "son": "child", "daughter": "child",
        "grandmother": "grandparent", "grandfather": "grandparent", "grandma": "grandparent",
        "grandpa": "grandparent", "relative": "other_relative"}
    # A substance use's value is "alcohol" for any drink and "tobacco" for any smoking, vaping or
    # nicotine (a drug keeps the name said, "acid", "weed"): these names for one, once SUBSTANCE_QUALIFIERS are
    # taken off ("beers", "alcohol dependence", "nicotine use"), are taken as it.
    SUBSTANCE_NAMES: ClassVar[dict[str, str]] = {
        **dict.fromkeys(("alcohol", "beer", "beers", "wine", "liquor", "whiskey", "whisky", "vodka", "rum",
                         "gin", "tequila", "bourbon", "brandy", "scotch", "cognac", "champagne", "hennessy",
                         "booze", "etoh", "ethanol", "drinking", "drink", "drinks", "mixed drink",
                         "mixed drinks", "alcoholic beverages", "alcoholic drinks", "cocktails", "shots"),
                        "alcohol"),
        **dict.fromkeys(("tobacco", "cigarette", "cigarettes", "cigar", "cigars", "smoking", "smoker",
                         "cigarette smoking", "nicotine", "vape", "vaping", "e-cigarette", "e-cigarettes",
                         "chewing tobacco", "chew", "snuff"), "tobacco")}
    SUBSTANCE_QUALIFIERS: ClassVar[frozenset[str]] = frozenset(
        "use abuse dependence dependency habit heavy social occasional daily regular history".split())

    entity: str
    member: str = "patient"
    value: str
    quotes: list[Quote]

    def __post_init__(self) -> None:
        self.entity = re.sub(r"[\s-]+", "_", self.entity.strip().lower())
        if self.entity not in self.ENTITIES:
            raise ValidationError(f"entity {self.entity!r} is not one of {', '.join(self.ENTITIES)}")
        member = re.sub(r"[\s-]+", "_", self.member.strip().lower())
        self.member = self.MEMBER_NAMES.get(member, member)
        if self.member not in self.MEMBERS:
            raise ValidationError(f"member {self.member!r} is not one of {', '.join(self.MEMBERS)}")
        if self.entity == "substance_use":
            name = " ".join(w for w in self.value.lower().split() if w not in self.SUBSTANCE_QUALIFIERS)
            self.value = self.SUBSTANCE_NAMES.get(name, self.value)
        _check_quotes(self)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "MedicalHistory":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class PatientCondition:
    """The patient's current condition, one item each, all of one kind (entity, "symptom"): an
    injury seen, reported or suspected, or anything else abnormal the patient reports or the
    crew observes, mental status included; where it is (body_site, when stated), and a description of it (value: the
    condition in clinical terms and what is stated about it, e.g. "knee pain, 7 out of 10, worse
    on standing"). The ENTITIES must match patient_condition.entities in prompts/_shared.yaml."""

    ENTITIES: ClassVar[tuple[str, ...]] = ("symptom",)

    entity: str
    body_site: Optional[str] = None
    value: str
    quotes: list[Quote]

    def __post_init__(self) -> None:
        self.entity = re.sub(r"[\s-]+", "_", self.entity.strip().lower())
        if self.entity not in self.ENTITIES:
            raise ValidationError(f"entity {self.entity!r} is not one of {', '.join(self.ENTITIES)}")
        _check_quotes(self)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "PatientCondition":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class MechanismOfInjury:
    """How the injury happened: its trauma type (entity, one of ENTITIES), what caused it (cause,
    one of CAUSES, e.g. "fall") and the circumstances stated (details, e.g. "from a ladder of
    about 3 m, landed on his back"). The ENTITIES and CAUSES must match mechanism_of_injury's
    entities and causes in prompts/_shared.yaml."""

    ENTITIES: ClassVar[tuple[str, ...]] = ("blunt", "penetrating", "thermal", "blast")
    CAUSES: ClassVar[tuple[str, ...]] = ("fall", "vehicle_collision", "pedestrian_struck", "assault", "gunshot",
                                         "stabbing", "cut", "burn", "explosion", "crush", "other")
    # Other names for a cause, taken as it.
    CAUSE_NAMES: ClassVar[dict[str, str]] = {
        "mvc": "vehicle_collision", "mva": "vehicle_collision", "motor_vehicle_collision": "vehicle_collision",
        "motorcycle_collision": "vehicle_collision", "bicycle_collision": "vehicle_collision",
        "car_crash": "vehicle_collision", "pedestrian": "pedestrian_struck", "gsw": "gunshot",
        "shooting": "gunshot", "stab": "stabbing", "laceration": "cut", "blast": "explosion"}

    entity: str
    cause: str
    details: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        self.entity = re.sub(r"[\s-]+", "_", self.entity.strip().lower())
        if self.entity not in self.ENTITIES:
            raise ValidationError(f"entity {self.entity!r} is not one of {', '.join(self.ENTITIES)}")
        cause = re.sub(r"[\s-]+", "_", self.cause.strip().lower())
        self.cause = self.CAUSE_NAMES.get(cause, cause)
        if self.cause not in self.CAUSES:
            raise ValidationError(f"cause {self.cause!r} is not one of {', '.join(self.CAUSES)}")
        _check_quotes(self)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "MechanismOfInjury":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


# --- interventions ----------------------------------------------------------------------------

@dataclass(kw_only=True)
class Intervention:
    """A procedure performed on the patient: its category (entity, one of ENTITIES), what was
    done and how (value: the procedure or device, then its settings, size or site, e.g.
    "intraosseous, right tibia"), and what it showed (findings: an ECG's or a scan's results,
    whether a procedure worked, e.g. "sinus tachycardia"), each when stated. The ENTITIES
    must match interventions.entities in prompts/_shared.yaml."""

    ENTITIES: ClassVar[tuple[str, ...]] = (
        "advanced_airway", "mechanical_ventilation", "oxygen_therapy", "chest_decompression",
        "ultrasound", "cardiac_monitoring", "electrical_therapy", "vascular_access",
        "spinal_motion_restriction", "blood_product", "cardiac_arrest_care",
    )
    # The entity the model gives an item that is not an intervention after all (a drug, a
    # vital sign reading); not one of ENTITIES, so parse() discards it, without an error.
    NOT_AN_INTERVENTION: ClassVar[str] = "not_an_intervention"

    entity: str
    value: Optional[str] = None
    findings: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        self.entity = re.sub(r"[\s-]+", "_", self.entity.strip().lower())
        if self.entity not in self.ENTITIES:
            raise ValidationError(f"entity {self.entity!r} is not one of {', '.join(self.ENTITIES)}")
        _check_quotes(self)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Intervention":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


# --- medications --------------------------------------------------------------------------------
#
# A medication is tracked as administrations: each bolus given or infusion started is one, with an
# id the extractor assigns ("ketamine-1"). The model reports actions: a new administration
# (Medication), or an update to one by its id (MedicationUpdate): details stated later, a new rate,
# or an infusion stopped. merge_medications() turns the log of actions into each administration's
# current state.

ROUTES: dict[str, tuple[str, ...]] = {
    # Each route, and the abbreviations of it that are accepted and stored as the route.
    "intravenous": ("iv",), "intraosseous": ("io",), "intramuscular": ("im",),
    "subcutaneous": ("sc", "sq", "subcut"), "intranasal": ("in",), "inhaled": ("neb", "nebulized"),
    "oral": ("po",), "sublingual": ("sl",), "buccal": (), "rectal": ("pr",), "transdermal": (),
}


def _check_route(obj: Any) -> None:
    """obj.route, when set, as one of ROUTES ("IV push" is intravenous)."""
    if obj.route is None:
        return
    route = obj.route.strip().lower()
    first = route.split()[0] if route else ""
    canonical = next((r for r, abbr in ROUTES.items()
                      if route == r or route in abbr or first == r or first in abbr), None)
    if canonical is None:
        raise ValidationError(f"route {obj.route!r} is not one of {', '.join(ROUTES)}")
    obj.route = canonical


@dataclass(kw_only=True)
class Medication:
    """A new administration: a bolus "given" or an infusion "started", the medication (entity,
    one of ENTITIES: "ketamine" for "ket"), and its dose, rate and route when stated. type
    follows from the action. A bolus has no rate. The ENTITIES must match medications.entities,
    and the routes medication_routes, in prompts/_shared.yaml."""

    ACTIONS: ClassVar[dict[str, str]] = {"given": "bolus", "started": "infusion"}
    ROUTES: ClassVar[dict[str, tuple[str, ...]]] = ROUTES
    ENTITIES: ClassVar[tuple[str, ...]] = (
        "epinephrine", "atropine", "adenosine", "amiodarone", "diltiazem", "isoproterenol",
        "metoprolol", "labetalol", "nitroglycerin", "furosemide", "norepinephrine", "phenylephrine",
        "vasopressin", "acetylsalicylic_acid", "clopidogrel", "ticagrelor", "heparin", "enoxaparin",
        "tenecteplase", "tranexamic_acid", "fibrinogen_concentrate",
        "prothrombin_complex_concentrate", "vitamin_k", "fentanyl", "morphine", "ketamine",
        "midazolam", "propofol", "haloperidol", "rocuronium", "succinylcholine", "lidocaine",
        "bupivacaine_with_epinephrine", "salbutamol", "ipratropium", "glycopyrrolate", "naloxone",
        "lipid_emulsion", "insulin", "dextrose_50", "octreotide", "calcium_chloride",
        "calcium_gluconate", "magnesium_sulfate", "sodium_bicarbonate", "potassium_chloride",
        "hypertonic_saline", "levetiracetam", "ondansetron", "dimenhydrinate", "metoclopramide",
        "diphenhydramine", "loperamide", "dexamethasone", "methylprednisolone", "ceftriaxone",
        "oxytocin", "misoprostol", "carboprost", "indomethacin", "normal_saline", "ringers_lactate",
        "dextrose_5_in_water", "sterile_water",
    )

    action: str
    entity: str
    type: Optional[str] = None  # set from the action
    dose: Optional[Number] = None
    dose_unit: Optional[str] = None
    rate: Optional[Number] = None
    rate_unit: Optional[str] = None
    route: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        self.action = self.action.strip().lower()
        if self.action not in self.ACTIONS:
            raise ValidationError(f"action {self.action!r} is not one of {', '.join(self.ACTIONS)}")
        self.type = self.ACTIONS[self.action]
        self.entity = re.sub(r"[\s-]+", "_", self.entity.strip().lower())
        if self.entity not in self.ENTITIES:
            raise ValidationError(f"entity {self.entity!r} is not one of {', '.join(self.ENTITIES)}")
        _check_range(self, "dose", 0)
        _check_range(self, "rate", 0)
        if self.type == "bolus" and self.rate is not None:
            raise ValidationError("a bolus (given) has no rate; an infusion is started")
        _check_route(self)
        _check_quotes(self)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "Medication":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass(kw_only=True)
class MedicationUpdate:
    """An update to an administration already extracted, named by its id (ref): "update" adds
    or corrects its details (dose, route, ...), "rate_changed" gives an infusion's new rate,
    "stopped" stops an infusion. Only what the update states is set. Whether ref exists, and
    is an infusion where that is needed, is checked by the extractor, which knows them."""

    ACTIONS: ClassVar[tuple[str, ...]] = ("update", "rate_changed", "stopped")
    DETAILS: ClassVar[tuple[str, ...]] = ("dose", "dose_unit", "rate", "rate_unit", "route")

    action: str
    ref: str
    dose: Optional[Number] = None
    dose_unit: Optional[str] = None
    rate: Optional[Number] = None
    rate_unit: Optional[str] = None
    route: Optional[str] = None
    quotes: list[Quote]

    def __post_init__(self) -> None:
        self.action = self.action.strip().lower()
        if self.action not in self.ACTIONS:
            raise ValidationError(f"action {self.action!r} is not one of {', '.join(self.ACTIONS)}")
        self.ref = self.ref.strip()
        if not self.ref:
            raise ValidationError("'ref' is missing")
        _check_range(self, "dose", 0)
        _check_range(self, "rate", 0)
        if self.action == "rate_changed" and self.rate is None:
            raise ValidationError("rate_changed has no rate")
        if self.action == "update" and all(getattr(self, f) is None for f in self.DETAILS):
            raise ValidationError("update states no detail (dose, dose_unit, rate, rate_unit, route)")
        _check_route(self)
        _check_quotes(self)

    @classmethod
    def from_dict(cls, d: Any, time_of: Optional[TimeOf] = None) -> "MedicationUpdate":
        return _from_dict(cls, d, time_of)

    def to_dict(self) -> dict:
        return _to_dict(self)


def _parse_medication(d: Any, time_of: Optional[TimeOf]) -> Union["Medication", "MedicationUpdate"]:
    """A medication action as a new administration or an update, by its action."""
    action = str(_dict(d).get("action") or "").strip().lower()
    if action in Medication.ACTIONS:
        return Medication.from_dict(d, time_of)
    if action in MedicationUpdate.ACTIONS:
        return MedicationUpdate.from_dict(d, time_of)
    raise ValidationError(f"action {action!r} is not one of "
                          f"{', '.join([*Medication.ACTIONS, *MedicationUpdate.ACTIONS])}")


def merge_medications(records: list[dict]) -> list[dict]:
    """Each administration's current state, from the medications log (records of actions, each new
    administration with its "id"), in the order they were given or started:

        {"id", "type", "entity", "dose", "dose_unit", "rate", "rate_unit", "route",
         "status" ("given", "running" or "stopped"), "codes": {...},
         "events": [{"segment", "action", "time", <what it set>, "quotes": [...]}]}

    Each event is one action, with its own quotes; its time is its earliest quote's. Fields
    never stated are None. An update to an id that doesn't exist is skipped.
    """
    admins: dict[Any, dict[str, Any]] = {}
    for record in records:
        for it in record.get("extractions") or []:
            action = it.get("action")
            quotes = it.get("quotes") or []
            time = min((q["time"] for q in quotes if isinstance(q, dict) and q.get("time") is not None), default=None)
            stated = {f: it[f] for f in MedicationUpdate.DETAILS if it.get(f) is not None}
            event = {"segment": record.get("segment"), "action": action, "time": time, **stated, "quotes": quotes}
            admin: Optional[dict[str, Any]]
            if action in Medication.ACTIONS:
                admin = {"id": it.get("id"), "type": Medication.ACTIONS[action],
                         "entity": it.get("entity"), **{f: it.get(f) for f in MedicationUpdate.DETAILS},
                         "status": "given" if action == "given" else "running",
                         "codes": {k: it[k] for k in ("atc", "rxnorm") if k in it},
                         "events": []}
                admins[admin["id"]] = admin
            else:
                admin = admins.get(it.get("ref"))
                if admin is None:
                    continue
                admin.update(stated)
                if action == "stopped":
                    admin["status"] = "stopped"
            admin["events"].append(event)
    return list(admins.values())


# Other spellings of a demographic's unit, taken as it when merging ("70 lbs" is "70 lb").
DEMOGRAPHIC_UNITS: dict[str, str] = {"lbs": "lb", "pound": "lb", "pounds": "lb", "kgs": "kg", "kilo": "kg", "kilos": "kg",
                                   "kilogram": "kg", "kilograms": "kg", "year": "years", "yrs": "years", "yr": "years",
                                   "y": "years", "month": "months", "mo": "months", "day": "days",
                                   "centimeters": "cm", "centimetres": "cm", "inch": "in", "inches": "in",
                                   "foot": "ft", "feet": "ft"}


def merge_demographics(records: list[dict]) -> list[dict]:
    """Each demographic the demographics log states, with the value most of its statements give
    and how much they agree, in field order (age, sex, weight, height):

        {"entity", "value", "unit", "support", "total", "agreement",
         "segments": [...], "quotes": [...], "alternatives": [{"value", "unit", "support", "segments"}]}

    Each segment that states a demographic is one vote for its value (a record holds at most one
    item per demographic). The value with the most votes wins, and a tie goes to the value stated
    last; support is its votes, total all the demographic's votes, agreement support / total.
    segments and quotes are the winning value's, in order; alternatives are the other values,
    most votes first. A number's unit is part of its value ("70 kg" and "70 lb" differ), but a
    statement without a unit counts for the same number with a unit (and age's unit is "years"
    when not stated); units are lowercase, other spellings taken as one (DEMOGRAPHIC_UNITS: "lbs"
    is "lb"). Sex has no unit.
    """
    votes: dict[str, list[tuple[Any, Optional[str], Any, list]]] = {}  # entity: [(value, unit, segment, quotes)]
    for record in records:
        for it in record.get("extractions") or []:
            entity = it.get("entity")
            if entity not in DEMOGRAPHICS or it.get("value") is None:
                continue
            unit = (it.get("unit") or "").strip().lower() or ("years" if entity == "age" else None)
            unit = DEMOGRAPHIC_UNITS.get(unit, unit) if unit else unit
            votes.setdefault(entity, []).append((it["value"], unit, record.get("segment"), it.get("quotes") or []))

    merged = []
    for entity in DEMOGRAPHICS:
        if entity not in votes:
            continue
        # Groups by (value, unit), a unitless statement joining a group of the same value with one.
        groups: dict[tuple[Any, Optional[str]], dict[str, Any]] = {}
        for value, unit, segment, quotes in votes[entity]:
            if unit is not None:
                groups.setdefault((value, unit), {"value": value, "unit": unit, "segments": [], "quotes": [], "last": -1})
        for i, (value, unit, segment, quotes) in enumerate(votes[entity]):
            key = (value, unit)
            if unit is None:
                key = next((k for k in groups if k[0] == value and k[1] is not None), key)
            group = groups.setdefault(key, {"value": value, "unit": unit, "segments": [], "quotes": [], "last": -1})
            group["segments"].append(segment)
            group["quotes"].extend(quotes)
            group["last"] = i
        ranked = sorted(groups.values(), key=lambda g: (len(g["segments"]), g["last"]), reverse=True)
        best, total = ranked[0], len(votes[entity])
        merged.append({
            "entity": entity, "value": best["value"], "unit": best["unit"],
            "support": len(best["segments"]), "total": total,
            "agreement": round(len(best["segments"]) / total, 2),
            "segments": best["segments"], "quotes": best["quotes"],
            "alternatives": [{"value": g["value"], "unit": g["unit"], "support": len(g["segments"]),
                              "segments": g["segments"]} for g in ranked[1:]],
        })
    return merged


def merge_mechanism(records: list[dict]) -> dict:
    """The mechanism of injury as a whole, from its log (one item per segment that states it), or
    {} when none is stated:

        {"entity", "cause", "details", "support", "total", "agreement",
         "segments": [...], "quotes": [...], "alternatives": [{"cause", "support", "segments"}]}

    The entity and the cause are each the one most segments give, a tie going to the one stated
    last; support is the segments giving that cause, total all the segments, agreement
    support / total, and alternatives the other causes, most segments first. Each item describes
    the whole mechanism so far, so details are the latest item's. segments and quotes are those of
    the items with the cause, in order.
    """
    items = [(record.get("segment"), it) for record in records for it in record.get("extractions") or []
             if it.get("cause")]
    if not items:
        return {}

    def ranked(field: str) -> list[tuple[Any, list]]:
        """The values of field, most segments first, a tie to the one stated last: (value, segments)."""
        segments: dict[Any, list] = {}
        last: dict[Any, int] = {}
        for i, (segment, it) in enumerate(items):
            segments.setdefault(it.get(field), []).append(segment)
            last[it.get(field)] = i
        return sorted(segments.items(), key=lambda kv: (len(kv[1]), last[kv[0]]), reverse=True)

    causes = ranked("cause")
    cause, segments = causes[0]
    return {
        "entity": ranked("entity")[0][0], "cause": cause, "details": items[-1][1].get("details"),
        "support": len(segments), "total": len(items), "agreement": round(len(segments) / len(items), 2),
        "segments": segments,
        "quotes": [q for _, it in items if it.get("cause") == cause for q in it.get("quotes") or []],
        "alternatives": [{"cause": c, "support": len(s), "segments": s} for c, s in causes[1:]],
    }


# Words that say nothing of which history item a value is ("takes metformin" and "metformin",
# "history of hypertension" and "hypertension", "allergic to penicillin" and "penicillin allergy").
HISTORY_STOP_WORDS = frozenset(
    "a an the of and or with in on at to for from per by as is was are be been has have had "
    "takes take taking taken took uses use using used history hx patient pt prior past previous "
    "known allergic allergy allergies".split())
HISTORY_SUFFIXES = ("ness", "ing", "ed", "es", "s")


def history_words(value: Any) -> frozenset[str]:
    """The words of a history value that say which item it is (without HISTORY_STOP_WORDS), each
    without the first of HISTORY_SUFFIXES it ends in (keeping at least 4 letters) and a final "e"
    ("seizures" and "seizure")."""
    def stem(w: str) -> str:
        for suffix in HISTORY_SUFFIXES:
            if w.endswith(suffix) and len(w) - len(suffix) >= 4:
                w = w[:-len(suffix)]
                break
        return w[:-1] if w.endswith("e") and len(w) > 4 else w
    return frozenset(stem(w) for w in re.findall(r"[a-z0-9]+", str(value or "").lower())
                     if w not in HISTORY_STOP_WORDS)


def same_history(a: frozenset[str], b: frozenset[str]) -> bool:
    """Whether two values' history_words name the same item: one's words are all in the other's
    ("diabetes" and "insulin-dependent diabetes", "metformin" and "metformin 500 mg twice
    daily"). A partial overlap is not enough: "type 1 diabetes" and "type 2 diabetes", or
    "takes lisinopril, may have missed this morning's dose" and the same of atorvastatin, are
    different items. (A qualifier that makes another disease, "pulmonary hypertension" for
    "hypertension", is still taken as the same.)"""
    if not (a and b):
        return a == b
    return a <= b or b <= a


def merge_medical_history(records: list[dict]) -> list[dict]:
    """The patient's medical history as a whole, from its log: each item once, however many
    segments state it, in the order first stated:

        {"entity", "member", "value", "support", "segments": [...], "quotes": [...]}

    Items of the same kind (entity) and member are the same item when their values name the same
    thing (same_history, against the value that first stated the item, so a plain "diabetes"
    joins "type 1 diabetes" but doesn't then bring "type 2 diabetes" with it). Its value
    is the fullest of them (the most history_words, a tie going to the one stated last); support
    is the segments that state it, segments those segments and quotes all its quotes, in order.
    There is no vote: history is a set of separate facts, usually stated once, and one statement
    is no less true for not being repeated.
    """
    groups: list[dict] = []
    for record in records:
        segment = record.get("segment")
        for it in record.get("extractions") or []:
            if not it.get("value"):
                continue
            entity, member = it.get("entity"), it.get("member") or "patient"
            ws = history_words(it["value"])
            group = next((g for g in groups if (g["entity"], g["member"]) == (entity, member)
                          and same_history(g["words"][0], ws)), None)
            if group is None:
                group = {"entity": entity, "member": member, "words": [], "values": [],
                         "segments": [], "quotes": []}
                groups.append(group)
            group["words"].append(ws)
            group["values"].append(it["value"])
            if segment not in group["segments"]:
                group["segments"].append(segment)
            group["quotes"] += it.get("quotes") or []
    out = []
    for g in groups:
        value = max(reversed(g["values"]), key=lambda v: len(history_words(v)))
        out.append({"entity": g["entity"], "member": g["member"], "value": value,
                    "support": len(g["segments"]), "segments": g["segments"], "quotes": g["quotes"]})
    return out


# --- per category ----------------------------------------------------------------------------

# The categories this module validates, and the entities each accepts (for the prompts).
ENTITIES: dict[str, tuple[str, ...]] = {
    "demographics": tuple(DEMOGRAPHICS),
    "vital_signs": tuple(VITAL_SIGNS),
    "medical_history": MedicalHistory.ENTITIES,
    "patient_condition": PatientCondition.ENTITIES,
    "interventions": Intervention.ENTITIES,
    "mechanism_of_injury": MechanismOfInjury.ENTITIES,
    "medications": Medication.ENTITIES,
}
CATEGORIES = tuple(ENTITIES)


def _parse_item(classes: dict[str, Any], d: Any, time_of: Optional[TimeOf] = None) -> Any:
    """The item d as the class its entity names, from classes."""
    name = _entity_name(_dict(d))
    if name not in classes:
        raise ValidationError(f"entity {name!r} is not one of {', '.join(classes)}")
    return classes[name].from_dict(d, time_of)


def parse(category: str, reply: Any, time_of: Optional[TimeOf] = None) -> tuple[Any, list[str]]:
    """A category of the model's reply as dataclasses, and one error per item that isn't valid
    (an invalid item is dropped, the rest are kept) and per quote time_of couldn't find
    (the quote is dropped). Quotes without a time are timed by time_of.

    demographics gives a Demographics, every other category a list.
    """
    not_found = []

    def timed(text: str) -> Optional[float]:
        t = time_of(text) if time_of is not None else None
        if t is None:
            not_found.append(f"{category}: quote not found in the transcript, dropped: {text!r}")
        return t

    obj, errors = _parse(category, reply, timed if time_of is not None else None)
    return obj, not_found + errors


def _parse(category: str, reply: Any, time_of: Optional[TimeOf]) -> tuple[Any, list[str]]:
    if category == "demographics":
        return Demographics.from_list(reply, time_of)
    if not isinstance(reply, list):
        return [], [f"{category}: must be a list, got {type(reply).__name__}"]
    items, errors = [], []
    for i, d in enumerate(reply):
        try:
            if category == "vital_signs":
                items.append(_parse_item(VITAL_SIGNS, d, time_of))
            elif category == "mechanism_of_injury":
                items.append(MechanismOfInjury.from_dict(d, time_of))
            elif category == "interventions":
                if isinstance(d, dict) and _entity_name(d) == Intervention.NOT_AN_INTERVENTION:
                    continue  # the model's own "this isn't an intervention": discarded, not an error
                items.append(Intervention.from_dict(d, time_of))
            elif category == "medications":
                items.append(_parse_medication(d, time_of))
            elif category == "patient_condition":
                items.append(PatientCondition.from_dict(d, time_of))
            else:
                items.append(MedicalHistory.from_dict(d, time_of))
        except ValidationError as e:
            errors.append(f"{category}[{i}]: {e}")
    return items, errors


def validate(category: str, reply: Any, time_of: Optional[TimeOf] = None) -> tuple[Any, list[str]]:
    """A category of the model's reply, checked, timed and back in the templates' format, and
    its errors (see parse).

    Every category is a list of its valid items (demographics: one per demographic, the
    last stated).
    """
    obj, errors = parse(category, reply, time_of)
    if category == "demographics":
        return obj.to_list(), errors
    return [it.to_dict() for it in obj], errors
