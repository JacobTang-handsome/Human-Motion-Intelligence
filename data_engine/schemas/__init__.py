"""Generate JSON Schema Draft 2020-12 from the public Python types."""
import json
from dataclasses import MISSING, fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import Literal, get_args, get_origin, get_type_hints

from data_engine.contracts import PUBLIC_CONTRACTS

def _schema(annotation):
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is UnionType:
        return {"anyOf": [_schema(item) for item in args]}
    if origin is Literal:
        return {"enum": list(args)}
    if origin is dict and args[0] is str:
        return {"type": "object", "additionalProperties": _schema(args[1])}
    if origin is tuple:
        if args[-1] is Ellipsis:
            return {"type": "array", "items": _schema(args[0])}
        return {"type": "array", "prefixItems": [_schema(item) for item in args],
                "minItems": len(args), "maxItems": len(args)}
    if is_dataclass(annotation):
        return {"$ref": f"#/$defs/{annotation.__name__}"}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return {"type": "string", "enum": [x.value for x in annotation]}
    return {"type": {int: "integer", float: "number", str: "string",
                     bool: "boolean", type(None): "null"}[annotation]}

def _references(schema):
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "$ref":
                yield value.rsplit("/", 1)[1]
            else:
                yield from _references(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _references(value)

def export_schemas(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    definitions = {}
    for model in PUBLIC_CONTRACTS:
        hints = get_type_hints(model)
        definitions[model.__name__] = {
            "type": "object", "additionalProperties": False,
            "properties": {f.name: _schema(hints[f.name]) for f in fields(model)},
            "required": [f.name for f in fields(model)
                         if (f.default is MISSING and f.default_factory is MISSING)
                         or f.name == "schema_version"],
        }
    for name in definitions:
        schema = {"$schema": "https://json-schema.org/draft/2020-12/schema",
                  "$ref": f"#/$defs/{name}", "$defs": definitions}
        # Include only definitions reachable from each public type.
        reachable = {}
        def visit(key):
            if key in reachable:
                return
            reachable[key] = definitions[key]
            for dependency in _references(definitions[key]):
                visit(dependency)
        visit(name)
        schema["$defs"] = reachable
        (directory / f"{name}.schema.json").write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
