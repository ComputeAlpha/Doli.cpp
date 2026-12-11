#!/usr/bin/env python3
"""Checks recorded HTTP exchanges against docs/contracts/openapi.yaml.

Usage: check_api_contract.py [--partial] OPENAPI.yaml EXCHANGES.jsonl

--partial skips check 4 (for recordings that call only some operations).

An exchange is one line of JSON written by server/tests/test_api_contract.cpp:
{method, path, request: {content_type, json?}, status, headers, json? | events? | bytes?}

Checks:
  1. every exchange matches an operation (path template and method) and a
     response status the operation lists;
  2. JSON bodies validate against the response schema, and SSE events (the
     x-sse-events map of the text/event-stream response) against their
     event's schema; an event the map does not name is an error;
  3. request bodies of successful exchanges validate against the request
     schema;
  4. every operation was called at least once with a 2xx answer.
Schemas are checked strictly: an object schema with `properties` and no
`additionalProperties` gets `additionalProperties: false`, so a field the
server sends but the contract does not list is an error.
Exits 1 on any failure, printing each one.
"""
import copy
import json
import re
import sys

import jsonschema
import yaml

METHODS = ("get", "put", "post", "delete", "patch")


def strict(doc):
    """Closes object schemas (see the module comment). A component used as
    an allOf base is left open where it is defined; the composite closes
    with unevaluatedProperties, and a plain $ref to the base is wrapped as
    {allOf: [$ref], unevaluatedProperties: false}."""
    bases = set()

    def find_bases(node):
        if isinstance(node, dict):
            for part in node.get("allOf", []):
                if isinstance(part, dict) and "$ref" in part:
                    bases.add(part["$ref"])
            for v in node.values():
                find_bases(v)
        elif isinstance(node, list):
            for v in node:
                find_bases(v)

    find_bases(doc)
    base_names = {b.rsplit("/", 1)[1] for b in bases}

    def walk(node, in_allof=False, top_name=None):
        if isinstance(node, dict):
            if "$ref" in node and node["$ref"] in bases and not in_allof:
                return {"allOf": [node], "unevaluatedProperties": False}
            out = {}
            for k, v in node.items():
                if k == "allOf":
                    out[k] = [walk(x, True) for x in v]
                else:
                    out[k] = walk(v)
            closed = "additionalProperties" in out or "unevaluatedProperties" in out or "allOf" in out
            if "properties" in out and not closed and top_name not in base_names:
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    out = walk({k: v for k, v in doc.items() if k != "components"})
    comps = dict(doc.get("components", {}))
    schemas = {}
    for name, sch in comps.get("schemas", {}).items():
        schemas[name] = walk(sch, top_name=name)
    comps = {k: (schemas if k == "schemas" else walk(v)) for k, v in comps.items()}
    out["components"] = comps
    return out


def main():
    args = sys.argv[1:]
    partial = "--partial" in args
    args = [a for a in args if a != "--partial"]
    spec = yaml.safe_load(open(args[0]))
    doc = strict(copy.deepcopy(spec))
    resolver = jsonschema.RefResolver.from_schema(doc)

    def validate(schema, value):
        v = jsonschema.Draft202012Validator(schema, resolver=resolver)
        errs = sorted(v.iter_errors(value), key=lambda e: list(e.absolute_path))
        return ["%s: %s" % ("/".join(str(p) for p in e.absolute_path) or "(root)", e.message[:300]) for e in errs[:5]]

    def deref(node):
        while isinstance(node, dict) and "$ref" in node:
            path = node["$ref"].lstrip("#/").split("/")
            node = doc
            for p in path:
                node = node[p]
        return node

    ops = []
    for tmpl, item in doc["paths"].items():
        rx = re.compile("^" + re.sub(r"\\\{[^}]+\\\}", "[^/]+", re.escape(tmpl)) + "$")
        literal = tmpl.count("{")
        for m in METHODS:
            if m in item:
                ops.append((literal, tmpl, rx, m, item[m]))
    ops.sort(key=lambda o: o[0])  # literal templates before parameterised ones

    failures = []
    called_ok = set()
    statuses = {}
    n = 0
    for line in open(args[1]):
        if not line.strip():
            continue
        x = json.loads(line)
        n += 1
        path = x["path"].split("?")[0]
        method = x["method"].lower()
        where = "%s %s -> %s" % (x["method"], x["path"], x["status"])
        match = [o for o in ops if o[2].match(path) and o[3] == method]
        if not match:
            failures.append(where + ": no such operation in the contract")
            continue
        _, tmpl, _, _, op = match[0]
        key = (method.upper(), tmpl)
        statuses.setdefault(key, set()).add(x["status"])
        resp = op.get("responses", {}).get(str(x["status"]))
        if resp is None:
            failures.append(where + ": status not listed for %s %s" % key)
            continue
        resp = deref(resp)
        if 200 <= x["status"] < 300:
            called_ok.add(key)
        content = resp.get("content", {})
        ctype = x.get("headers", {}).get("content-type", "").split(";")[0].strip()
        if not content:
            if x.get("json") is not None or x.get("events"):
                failures.append(where + ": the contract lists no body, the server sent " + ctype)
            continue
        if ctype not in content:
            failures.append(where + ": content type %r not in %s" % (ctype, sorted(content)))
            continue
        media = content[ctype]
        if ctype == "application/json":
            for e in validate(media.get("schema", {}), x.get("json")):
                failures.append(where + ": " + e)
        elif ctype == "text/event-stream":
            events = media.get("x-sse-events", {})
            for i, ev in enumerate(x.get("events", [])):
                schema = events.get(ev["event"])
                if schema is None:
                    failures.append("%s: event %d %r not in x-sse-events" % (where, i, ev["event"]))
                    continue
                for e in validate(schema, ev["data"]):
                    failures.append("%s: event %d %s: %s" % (where, i, ev["event"], e))
        # Request body of a successful call.
        req = x.get("request", {})
        if 200 <= x["status"] < 300 and "json" in req:
            rb = deref(op.get("requestBody", {}))
            schema = rb.get("content", {}).get("application/json", {}).get("schema")
            if schema is None:
                failures.append(where + ": a JSON request body, but the contract lists none")
            else:
                for e in validate(schema, req["json"]):
                    failures.append(where + ": request: " + e)

    total_ops = {(o[3].upper(), o[1]) for o in ops}
    for key in sorted(set() if partial else total_ops - called_ok):
        failures.append("%s %s: never called with a 2xx answer" % key)

    print("contract: %d exchanges, %d of %d operations called successfully" % (n, len(called_ok), len(total_ops)))
    for key in sorted(statuses) if not partial else []:
        listed = {int(s) for s in deref_ops(ops, key)}
        missing = sorted(listed - statuses[key])
        if missing:
            print("  (not exercised: %s %s -> %s)" % (key[0], key[1], ", ".join(map(str, missing))))
    for f in failures:
        print("FAIL " + f)
    return 1 if failures else 0


def deref_ops(ops, key):
    for o in ops:
        if (o[3].upper(), o[1]) == key:
            return [s for s in o[4].get("responses", {}) if s.isdigit()]
    return []


if __name__ == "__main__":
    sys.exit(main())
