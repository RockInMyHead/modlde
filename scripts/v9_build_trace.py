"""Instrument a checksum-pinned copy of the chat for public-case replay only."""
import argparse
from hashlib import sha256
from pathlib import Path


IMPORTS = '''from v9_trace import identify as v9_identify, record as v9_record
'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Trace anchor drifted: {old[:120]}")
    return text.replace(old, new, 1)


def instrument(text):
    text = replace_once(text, "import argparse", IMPORTS + "import argparse")
    anchor = '            scan=case.get("scan","")'
    text = replace_once(text, anchor,
        '            trace_case = v9_identify(question, document)\n'
        '            if self.server.server_port != 18768 or trace_case is None:\n'
        '                return self.send(dict(error="Document excluded from public benchmark"),403)\n' + anchor)
    anchor = '            session=self.headers.get("X-Vindex-Session","")'
    text = replace_once(text, anchor, '            payload["_v9_public_case"] = trace_case\n' + anchor)
    anchor = '            raw="".join(output).strip()'
    text = replace_once(text, anchor, anchor + '''
            trace_checks = {}
            def v9_check(name, ok):
                trace_checks[name] = bool(ok)
                return ok
            v9_record("raw", payload, prompt=prompt, turns=turns, raw=raw,
                      source_refs=payload.get("sources", []), finish=event.finish_reason,
                      seconds=monotonic()-began, first_token_seconds=first_event)
'''.rstrip())
    anchor = '            if with_document and guard_facts:\n                result=screen_prose_evidence'
    text = replace_once(text, anchor, '            v9_record("render", payload, result=result)\n' + anchor)
    for old, new in (
        ('invalid=not result["answer"] or (not latex_template and not private_text(result["answer"],identity=True)) or (with_document and event.finish_reason!="stop")',
         'invalid=not v9_check("nonempty_answer", result["answer"]) or (not latex_template and not v9_check("language_identity", private_text(result["answer"],identity=True))) or (with_document and not v9_check("completed", event.finish_reason=="stop"))'),
        ('not formal_grounds_explained(result):', 'not v9_check("formal_grounds", formal_grounds_explained(result)):'),
        ('invalid=duplicated_quotation(result) or not verified', 'invalid=not v9_check("no_duplicate_quotation", not duplicated_quotation(result)) or not v9_check("operative_outcome", verified)'),
        ('invalid=not verified_pending(result)', 'invalid=not v9_check("pending_status", verified_pending(result))'),
        ('invalid=not (checked_appeal_venue(payload["question"],payload["appeal_edition"],result)\n                             and checked_part_ten(payload["question"],payload["appeal_edition"],result))',
         'invalid=not v9_check("appeal_edition", checked_appeal_venue(payload["question"],payload["appeal_edition"],result)\n                             and checked_part_ten(payload["question"],payload["appeal_edition"],result))'),
        ('invalid=not supported_numeric_references(result,payload["document"],payload["question"])',
         'invalid=not v9_check("supported_numeric_references", supported_numeric_references(result,payload["document"],payload["question"]))'),
    ):
        text = replace_once(text, old, new)
    anchor = '            if not court_point and ((excerpt and (invalid or not excerpt.accepts(result)))'
    text = replace_once(text, anchor, '''
            v9_record("checks", payload, checks=trace_checks, invalid=invalid,
                      result=result, gaps=gaps, seconds=monotonic()-began)
'''.lstrip("\n") + anchor)
    anchor = '            watchdog.finish(future,result)\n            print(f"reply tokens='
    return replace_once(text, anchor, '            v9_record("final", payload, result=result, seconds=monotonic()-began)\n' + anchor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    source = args.original.read_bytes()
    if args.expected_sha256 != sha256(source).hexdigest():
        raise ValueError("Unexpected upstream chat version")
    updated = instrument(source.decode())
    compile(updated, str(args.output), "exec")
    with args.output.open("x") as out:
        out.write(updated)


if __name__ == "__main__":
    main()
