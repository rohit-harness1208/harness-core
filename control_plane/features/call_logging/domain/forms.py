"""Server-driven form model — the SDUI vocabulary as typed data.

SRP: represent a form definition (sections, fields, actions) + prefilled values
and serialize it to the wire envelope the dumb frontend renders. No I/O, no CRM
knowledge. See FORM_SCHEMA.md for the contract this encodes.

Personas author these (``personas/<persona>_form.py``); ``GetFormDefinition``
serializes them. ``to_dict`` is present-only — it omits unset/false attributes so
the payload stays lean and stable.

Copied from ``libs/forms/form.py``. Changes: imports point at this feature's
copies (and connectors' recorded copies); nothing else changed.
"""

from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "1"


def _compact(data: dict) -> dict:
    """Drop None, empty collections, and False flags; keep 0 and real values.

    ``label`` is the one exception: an explicit "" is a deliberate "no label
    of its own" (e.g. ABS's call_time, sharing call_date's single "Datetime"
    label — see abs_form.py), distinct from never setting one at all. Dropping
    it like every other blank would make the two indistinguishable on the
    wire, and the frontend's `field.label ?? field.id` fallback would then
    render the field's raw id instead of staying blank.
    """
    out: dict = {}
    for key, value in data.items():
        if key == "label" and value == "":
            out[key] = value
            continue
        if value is None or value == "" or value == () or value == [] or value == {}:
            continue
        if value is False:  # boolean flags are present-only when True
            continue
        out[key] = value
    return out


@dataclass(frozen=True)
class Field:
    """One form field. Only ``id``/``type`` are required; the rest are optional
    and serialized only when set (see FORM_SCHEMA §3, §6)."""

    id: str
    type: str
    label: str | None = None
    section: str | None = None
    order: int | None = None
    required: bool = False
    readonly: bool = False
    default: Any = None
    options: tuple[dict, ...] = ()  # inline {label, value} list
    options_source: str | None = None  # OR an action id that fetches them
    # This field's options are a STATIC function of another field's CURRENT value
    # (e.g. Interaction Status depends on Interaction Type) — the FE resolves
    # this client-side from `values[trigger_field]`, no network round-trip. Use
    # this instead of `options`/`options_source` for a field whose full options
    # table is already known up front (nothing to fetch from a live CRM read);
    # for a genuinely live/CRM-backed dependency, options_source + an on_change
    # action is still the right tool.
    # {"trigger_field": str, "options_by_value": {value: (option, ...)}}
    dependent_options: dict | None = None
    visible_when: dict | None = None
    enabled_when: dict | None = None
    # Conditionally required: same {field, op, value} rule shape as the two
    # above. When it matches, the field behaves exactly as `required` (red
    # asterisk + blocks submit); when it doesn't, the field is optional. Use
    # this instead of `required` for a field only mandatory under another
    # field's value (e.g. ABS's Joint Interaction Number, required only when
    # Special Activity is "Joint Interaction-MSL").
    required_when: dict | None = None
    validators: tuple[dict, ...] = ()
    max_length: int | None = None
    reorderable: bool = False  # multiselect drag-to-reorder priority
    first_is_primary: bool = False  # multiselect: first value is the primary account
    # multiselect + first_is_primary: the primary (first) entry can't be replaced or
    # removed — the FE still allows ADDING more entries, just not swapping/deleting the
    # first one. Distinct from `readonly` (which blocks the whole field).
    primary_locked: bool = False
    # searchable: options come from a type-ahead query against options_source (the
    # FE debounces to GET /options/<source>?q=…), not an embedded/full list — for
    # large sources (e.g. reps). min_chars gates when the search fires.
    searchable: bool = False
    min_chars: int | None = None
    full_width: bool = False  # span the full row in the grid
    entity: str | None = None  # entity_picker: "HCP" | "HCO"
    help: str | None = None
    placeholder: str | None = None
    # group / dynamic_group:
    item_fields: tuple[str, ...] = ()
    source: str | None = None  # dynamic_group: driving field id
    empty_text: str | None = None
    # A repeating group whose item_fields have no field of their own elsewhere in
    # the form (so there's no sibling Field to pull static `.options` from, unlike
    # dynamic_group's reaction/time_spent) can carry each such sub-field's static
    # option list here: {item_field_id: (option, ...)}. Cascading/live-fetched
    # sub-fields (e.g. a per-entry Category/Topic) are NOT listed here — those
    # still go through options_source per entry, client-side.
    item_field_options: dict[str, tuple[dict, ...]] = field(default_factory=dict)
    # computed_count: field ids whose (array) lengths are summed for a derived count
    # (e.g. Total Attendees = accounts + co-attendees).
    sources: tuple[str, ...] = ()
    # computed_count: when True the derived count is a pre-filled DEFAULT the user can
    # override (renders as an editable number), instead of a read-only display.
    editable: bool = False

    def to_dict(self) -> dict:
        return _compact(
            {
                "id": self.id,
                "type": self.type,
                "label": self.label,
                "section": self.section,
                "order": self.order,
                "required": self.required,
                "readonly": self.readonly,
                "default": self.default,
                "options": list(self.options),
                "options_source": self.options_source,
                "dependent_options": (
                    {
                        "trigger_field": self.dependent_options["trigger_field"],
                        "options_by_value": {
                            k: list(v)
                            for k, v in self.dependent_options[
                                "options_by_value"
                            ].items()
                        },
                    }
                    if self.dependent_options
                    else None
                ),
                "visible_when": self.visible_when,
                "enabled_when": self.enabled_when,
                "required_when": self.required_when,
                "validators": list(self.validators),
                "max_length": self.max_length,
                "reorderable": self.reorderable,
                "first_is_primary": self.first_is_primary,
                "primary_locked": self.primary_locked,
                "searchable": self.searchable,
                "min_chars": self.min_chars,
                "full_width": self.full_width,
                "entity": self.entity,
                "help": self.help,
                "placeholder": self.placeholder,
                "item_fields": list(self.item_fields),
                "source": self.source,
                "empty_text": self.empty_text,
                "sources": list(self.sources),
                "editable": self.editable,
                "item_field_options": {
                    k: list(v) for k, v in self.item_field_options.items()
                },
            }
        )


@dataclass(frozen=True)
class Section:
    """A layout group; ``repeatable`` sections (attendees) render N times."""

    id: str
    title: str
    order: int | None = None
    repeatable: bool = False
    min: int | None = None
    max: int | None = None

    def to_dict(self) -> dict:
        return _compact(
            {
                "id": self.id,
                "title": self.title,
                "order": self.order,
                "repeatable": self.repeatable,
                "min": self.min,
                "max": self.max,
            }
        )


@dataclass(frozen=True)
class Action:
    """A triggered side-effect referencing a product-layer operation (FORM_SCHEMA §7)."""

    id: str
    trigger: str  # on_load | on_change | on_submit
    operation: str  # a product-layer use-case/op name
    on: str | None = None  # field id (for on_change)
    inputs: dict = field(default_factory=dict)
    apply: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _compact(
            {
                "id": self.id,
                "trigger": self.trigger,
                "on": self.on,
                "operation": self.operation,
                "inputs": self.inputs,
                "apply": self.apply,
            }
        )


@dataclass(frozen=True)
class FormDefinition:
    """A complete server-driven form: structure + prefilled values + submit."""

    form_id: str
    sections: tuple[Section, ...] = ()
    fields: tuple[Field, ...] = ()
    actions: tuple[Action, ...] = ()
    values: dict = field(default_factory=dict)
    submit: dict = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "form_id": self.form_id,
            "sections": [s.to_dict() for s in self.sections],
            "fields": [f.to_dict() for f in self.fields],
            "actions": [a.to_dict() for a in self.actions],
            "values": self.values,
            "submit": self.submit,
        }
