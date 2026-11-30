"""Argument validation for tool calls — a strict subset of JSON Schema.

The model produces the arguments, so the arguments are untrusted input. They
are checked against the schema the tool *declared*, before the handler sees
them, and anything the schema does not describe is refused rather than
ignored: an unknown key is a model that believes the tool does something it
does not, and silently dropping it would let that belief survive into the
answer.

Only what the tool schemas use is implemented: `type`, `enum`, `properties`,
`required`, `additionalProperties`, `items`, `minimum`, `maximum`, `minItems`,
`maxItems`, `minLength`, `maxLength`, and `oneOf` of simple alternatives.
"""

from __future__ import annotations

from typing import Any

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


class ArgumentError(ValueError):
    """The arguments do not satisfy the tool's declared schema."""


def _type_ok(value: Any, expected: str) -> bool:
    if expected in ("integer", "number") and isinstance(value, bool):
        return False  # True is an int in Python and is not a residue number
    return isinstance(value, _TYPES[expected])


def validate(value: Any, schema: dict, path: str = "arguments") -> None:
    """Raise `ArgumentError` naming the first violation."""
    if "oneOf" in schema:
        errors = []
        for alternative in schema["oneOf"]:
            try:
                validate(value, alternative, path)
                return
            except ArgumentError as exc:
                errors.append(str(exc))
        raise ArgumentError(f"{path}: matches none of the allowed shapes ({'; '.join(errors)})")

    expected = schema.get("type")
    if expected is not None:
        options = expected if isinstance(expected, list) else [expected]
        if not any(_type_ok(value, option) for option in options):
            raise ArgumentError(
                f"{path}: expected {' or '.join(options)}, got {type(value).__name__}"
            )

    if "enum" in schema and value not in schema["enum"]:
        raise ArgumentError(f"{path}: {value!r} is not one of {schema['enum']}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ArgumentError(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ArgumentError(f"{path}: {value} is above the maximum {schema['maximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ArgumentError(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ArgumentError(f"{path}: longer than {schema['maxLength']} characters")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ArgumentError(f"{path}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ArgumentError(f"{path}: allows at most {schema['maxItems']} items")
        if "items" in schema:
            for position, item in enumerate(value):
                validate(item, schema["items"], f"{path}[{position}]")

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                raise ArgumentError(f"{path}: missing required field {name!r}")
        if schema.get("additionalProperties", True) is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise ArgumentError(
                    f"{path}: unknown field(s) {unknown}; this tool accepts {sorted(properties)}"
                )
        for name, item in value.items():
            if name in properties:
                validate(item, properties[name], f"{path}.{name}")
