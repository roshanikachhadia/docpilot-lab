"""Dotpilot-lab - student-owned ingestion module (D01-T05, D02-T01..T04).

OWNER
    STUDENT-OWNED (learner code). NOT part of the supplied reference kit.
    This module imports nothing from the reference kit and is never imported
    by it.

TASKS
    D01-T05 step 2 - normalize_document(raw).
    D02-T01       - load_development_documents(), classify_input()
    D02-T02       - extract_training_text()
    D02-T03       - validate_types(), boundary supplier -> vendor mapping
    D02-T04       - field evidence objects, verify_evidence()

CONTRACT (step 6 of the task - drawn before writing the code)
    normalize_document(raw) -> (record: dict, warnings: list[str])

    input  : one dict-shaped raw extraction result (fictional test data)
    output : a NEW record dict plus a NEW warnings list, returned together
    pure   : no messages, no database, no file writes, no clock, no network;
             `raw` is never mutated - a new dict is built
    rules  : - supplier whitespace is trimmed
             - document_id is preserved exactly (never invented)
             - currency and total are copied as strings, never parsed
             - absent values stay ABSENT (no key is added) and are reported
               as warnings; nothing is defaulted, not even to 0 or ""
             - keys outside KNOWN_FIELDS are preserved verbatim and flagged
               as preserved_extra_field:<name> (documented choice for
               D01-T07 step 4: keep harmless metadata, never drop it
               silently)
    errors : a non-dict input raises TypeError - that is a programming
             mistake, not a document defect, so it is not converted into a
             warning.

WHY IT LIVES ALONE (ingest.py, not app.py)
    Normalizing messy input is a different failure domain from reviewing a
    clean record: it is where whitespace, missing keys and unexpected
    metadata are handled. Keeping it separate lets a test feed raw junk in
    and assert an exact (record, warnings) pair without importing the
    review/status logic at all.

SAFETY
    Offline, deterministic, standard library only. No network, no API key,
    no paid call, no real customer data. All values are fictional.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# The fields this tiny example knows about. Anything else is metadata that
# is preserved but never interpreted.
KNOWN_FIELDS: tuple[str, ...] = (
    "document_id",
    "supplier",
    "currency",
    "total",
    "due_date",
)


def _copy_string_field(
    raw: dict,
    record: dict,
    warnings: list[str],
    field: str,
    *,
    trim: bool = False,
) -> None:
    """Copy one expected field into `record`, appending any warning.

    Internal helper for normalize_document; not part of the public contract.
    """
    if field not in raw or raw[field] is None:
        warnings.append(f"missing_{field}")   # absent -> stays absent
        return

    value = raw[field]
    if not isinstance(value, str):
        # Reported, never coerced: silently str()-ing a number would hide a
        # broken exporter, and int/float money is Day 2's problem to parse.
        warnings.append(f"type_not_string:{field}")
        record[field] = value
        return

    if trim:
        stripped = value.strip()
        if stripped != value:
            warnings.append(f"trimmed_{field}_whitespace")
        if not stripped:
            warnings.append(f"empty_{field}")
        value = stripped

    record[field] = value


def normalize_document(raw: dict) -> tuple[dict, list[str]]:
    """Trim, copy and report one raw document without inventing anything.

    Returns ``(record, warnings)``. Absent fields are reported, not filled.
    See the module docstring for the full contract.
    """
    if not isinstance(raw, dict):
        raise TypeError(
            f"normalize_document expects a dict, got {type(raw).__name__}"
        )

    warnings: list[str] = []
    record: dict = {}

    # 1. identity - preserved exactly; an absent id is a warning, never a
    #    generated value (a document without identity cannot be traced).
    if "document_id" not in raw or raw["document_id"] is None:
        warnings.append("missing_document_id")
    else:
        record["document_id"] = raw["document_id"]

    # 2. supplier - the only field trimmed today.
    _copy_string_field(raw, record, warnings, "supplier", trim=True)

    # 3. currency and total - copied as strings, never parsed, never summed.
    _copy_string_field(raw, record, warnings, "currency")
    _copy_string_field(raw, record, warnings, "total")

    # 4. everything still present (due_date and any extra metadata): copied
    #    through untouched. Extras are flagged so they stay visible.
    for key, value in raw.items():
        if key in record or key in ("document_id", "supplier",
                                    "currency", "total"):
            continue
        record[key] = value
        if key not in KNOWN_FIELDS:
            warnings.append(f"preserved_extra_field:{key}")

    return record, warnings


# ---------------------------------------------------------------------------
# D02-T01 - development fixture loading and input routing (steps 4-5).
#
# INPUT ROUTING RULES (workbook step 4 comments, stated up front):
#   1. already-extracted structured fields  -> validate   (classify: structured)
#   2. fixture wrapper with usable text     -> parse that text (classify: text)
#   3. image, or text that is empty/blank   -> OCR or human review
#                                              (classify: needs_ocr)
#   4. unknown format / missing tools       -> unsupported_input. NEVER a
#      guessed record: an unroutable input is reported as unsupported so
#      no field value can be invented for it.
# ---------------------------------------------------------------------------

FIXTURES_PATH: Path = Path(__file__).resolve().parent / "fixtures" / "documents.json"

# Formats that are pictures of a page: they have no text layer to parse,
# so they need OCR or a human review route (classify: needs_ocr).
IMAGE_FORMATS: frozenset[str] = frozenset({"image", "png", "jpg", "jpeg", "scan"})


def load_development_documents(
    path: Path | str | None = None,
) -> list[dict]:
    """Read fixtures/documents.json and return ONLY the development records.

    D02-T01 step 4 contract
      - uses json.load (standard library, no eval, no custom parser)
      - selects the "documents" list, then keeps split == "dev" ONLY
      - holdout entries are never returned, never printed and never passed
        to any other function from here - this function is the single
        place the file is read, and what it hands back is dev-only
      - returns a NEW list so callers cannot reshape the file's structure

    Routing comments live at the top of this section (structured -> validate;
    usable text -> parse; image/empty -> OCR or review; unknown ->
    unsupported_input, never a guessed record).
    """
    source = Path(path) if path is not None else FIXTURES_PATH
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    documents = payload.get("documents")
    if not isinstance(documents, list):
        raise ValueError("fixtures/documents.json has no 'documents' list")

    # split == "dev" is the ONLY selection criterion; holdout stays in the
    # file and is dropped here without being copied into the result.
    development = [d for d in documents if isinstance(d, dict)
                   and d.get("split") == "dev"]
    return list(development)


def classify_input(item: object) -> str:
    """Route one tiny task-defined input dict to its ingestion lane.

    D02-T01 step 5 contract
      input : dict with at least a "format" key; "text" key where relevant
      output: exactly one of
              "structured"  - already extracted fields -> validate
              "text"        - usable text -> parse it
              "needs_ocr"   - image, or empty/whitespace text -> OCR or
                              human review (this is the documented review
                              route, NOT a fabricated record)
              "unsupported" - unknown format or wrong shape -> stop; a
                              missing tool produces unsupported_input, not
                              a guessed record
      pure  : no I/O, no clock, no mutation of `item`
    """
    if not isinstance(item, dict):
        return "unsupported"

    fmt = str(item.get("format", "")).strip().lower()
    text = item.get("text")

    # 1. already-structured record (e.g. a JSON fixture wrapper) -> validate
    if fmt in {"json", "structured"}:
        return "structured"

    # media-type style values such as "image/png" -> look at the part after
    # the slash as well, so "image/png" and bare "png" route identically
    base = fmt.split("/", 1)[-1].strip()
    if fmt in IMAGE_FORMATS or base in IMAGE_FORMATS:
        # 3a. an image has no text layer to read here -> OCR or human review
        return "needs_ocr"

    # 2 / 3b. labelled text: usable only if it contains non-space content.
    #         Whitespace is not useful extracted text (workbook hint).
    if fmt == "text":
        if isinstance(text, str) and text.strip():
            return "text"
        return "needs_ocr"   # empty text -> OCR or human review route

    # 4. unknown format -> unsupported, never a guessed record
    return "unsupported"


# ---------------------------------------------------------------------------
# D02-T02 - extract_training_text() (tiny labelled text format).
#
# DOCUMENTED LABELS - the ONLY ones this parser supports
#   Vendor, Invoice, Currency, Item, Tax, Total (matched case-insensitively).
# Every other label is recorded as an unsupported_label issue and ignored:
# a value is never invented for a label we do not document.
#
# CONTRACT
#   extract_training_text(text, document_id) -> dict with keys:
#     document_id  : passed through unchanged (never generated)
#     source_text  : the COMPLETE original text, preserved byte-for-byte
#     fields       : normalized (trimmed) values, missing -> None
#                    - "Invoice" maps to canonical "invoice_number"
#                    - money stays a STRING (never float, never summed here)
#                    - "Item" lines become {description, quantity, unit_price}
#                      strings split on "|"; absent -> None
#     raw_values   : the untrimmed value exactly as it appeared after the
#                    FIRST colon, kept BESIDE the normalized value so any
#                    normalization stays visible
#     spans        : field -> [(start, end)] character spans of each
#                    occurrence in source_text (observed, never guessed)
#     issues       : list of {"code", "detail", "spans"[, "candidates"]}.
#                    Codes: missing_total, ambiguous_total,
#                    malformed_item_line, unsupported_label,
#                    duplicate_field, empty_value
#   Conflicting duplicate Totals -> ambiguous_total listing BOTH candidates
#   and both spans; fields["total"] stays None. Never last-value-wins.
#   Pure: no I/O, no clock, no mutation of `text`.
# ---------------------------------------------------------------------------

# Documented label -> canonical field name.
DOCUMENTED_LABELS: dict[str, str] = {
    "vendor": "vendor",
    "invoice": "invoice_number",
    "currency": "currency",
    "item": "item",
    "tax": "tax",
    "total": "total",
}

# Scalar (single-value) fields of the labelled format.
SCALAR_FIELDS: tuple[str, ...] = (
    "vendor", "invoice_number", "currency", "tax", "total",
)


def extract_training_text(text: str, document_id: str) -> dict:
    """Parse one tiny fictional document in the documented labelled format.

    See the CONTRACT comment above this function for the full rules.
    """
    if not isinstance(text, str):
        raise ValueError(
            f"extract_training_text expects a string, got {type(text).__name__}"
        )
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("document_id must be a non-empty string")

    fields: dict = {name: None for name in SCALAR_FIELDS}
    fields["lines"] = None          # absent optional field stays None
    raw_values: dict = {}
    spans: dict = {name: [] for name in SCALAR_FIELDS}
    issues: list[dict] = []
    total_candidates: list[tuple[str, tuple[int, int]]] = []

    position = 0  # absolute offset of the current line inside `text`
    for line in text.split("\n"):
        line_start = position
        position += len(line) + 1  # +1 for the newline that was split off

        if ":" not in line:
            continue  # not a labelled line; the documented format only

        colon = line.find(":")  # FIRST colon splits label from value
        label_text = line[:colon].strip()
        label = label_text.lower()
        raw_value = line[colon + 1:]
        value = raw_value.strip()

        # Absolute span of the TRIMMED value inside the original text.
        lead = len(raw_value) - len(raw_value.lstrip())
        value_start = line_start + colon + 1 + lead
        value_span = (value_start, value_start + len(value))

        # 1. labels outside the documented set -> issue, never a guessed field
        if label not in DOCUMENTED_LABELS:
            issues.append({
                "code": "unsupported_label",
                "detail": f"label '{label_text}' is not documented",
                "spans": [(line_start, line_start + len(line[:colon]))],
            })
            continue

        target = DOCUMENTED_LABELS[label]

        # 2. a labelled but empty value carries no fact -> None + issue
        if value == "":
            issues.append({
                "code": "empty_value",
                "detail": f"{target} has no value after the colon",
                "spans": [value_span],
            })
            continue

        # 3. Item lines: description | quantity | unit_price (all strings)
        if target == "item":
            parts = [part.strip() for part in value.split("|")]
            if len(parts) != 3 or any(part == "" for part in parts):
                # malformed -> issue with the observed span; the line is NOT
                # added to `lines`, so no partial item is ever invented
                issues.append({
                    "code": "malformed_item_line",
                    "detail": ("expected 'description | quantity | unit_price', "
                               f"got '{value}'"),
                    "spans": [value_span],
                })
                continue
            if fields["lines"] is None:
                fields["lines"] = []
            fields["lines"].append({
                "description": parts[0],
                "quantity": parts[1],
                "unit_price": parts[2],
            })
            raw_values.setdefault("items", []).append(raw_value)
            continue

        # 4. Total: collect every candidate; the verdict comes after the loop
        #    so a conflicting duplicate can never become last-value-wins.
        if target == "total":
            total_candidates.append((value, value_span))
            spans["total"].append(value_span)
            raw_values.setdefault("total", raw_value)
            continue

        # 5. scalar fields: first occurrence wins; a differing repeat is a
        #    visible conflict, not a silent overwrite.
        spans[target].append(value_span)
        if fields[target] is None:
            fields[target] = value
            raw_values[target] = raw_value
        elif fields[target] != value:
            issues.append({
                "code": "duplicate_field",
                "detail": (f"{target}: '{fields[target]}' vs '{value}' "
                           "(first value kept, conflict flagged)"),
                "spans": [value_span],
            })

    # --- verdicts that need the whole text -------------------------------
    if not total_candidates:
        issues.append({
            "code": "missing_total",
            "detail": "no 'Total:' label found in the source text",
            "spans": [],
        })
    else:
        distinct = {value for value, _ in total_candidates}
        if len(distinct) > 1:
            # Both candidates and BOTH spans are preserved; no winner chosen.
            issues.append({
                "code": "ambiguous_total",
                "detail": "conflicting Total values; no winner chosen",
                "spans": [span for _, span in total_candidates],
                "candidates": [value for value, _ in total_candidates],
            })
            fields["total"] = None
        else:
            fields["total"] = total_candidates[0][0]

    return {
        "document_id": document_id,
        "source_text": text,
        "fields": fields,
        "raw_values": raw_values,
        "spans": spans,
        "issues": issues,
        "evidence": _build_evidence(text, document_id, fields, spans),
    }


def _build_evidence(
    text: str,
    document_id: str,
    fields: dict,
    spans: dict,
) -> list[dict]:
    """D02-T04: field-evidence objects for vendor, invoice_number, total.

    Each object has exactly: field, value, document_id, locator, quote.
      - locator is an OBSERVED character span {kind, start, end,
        source_path}; source_path stays None here because this function only
        receives text (extract_fixture_record fills the real path). No page
        number is ever invented.
      - quote is the exact source substring at that span.
      - value is the normalized (trimmed, canonical) value; the untrimmed
        original lives separately in raw_values - three representations,
        none overwritten.
    Only the FIRST span of a non-total field backs the value that was kept
    (a conflicting repeat is an issue, not evidence for the kept value).
    For total, EVERY candidate gets its own evidence object - in the
    ambiguous case both candidates remain provable.
    """
    evidence: list[dict] = []
    for field in ("vendor", "invoice_number", "total"):
        field_spans = spans.get(field) or []
        if not field_spans:
            continue  # absent field -> nothing to prove
        if field == "total":
            # one entry per observed candidate
            targets = [
                (span, fields["total"] if fields["total"] is not None
                 else text[span[0]:span[1]])
                for span in field_spans
            ]
        else:
            targets = [(field_spans[0], fields[field])]
        for (start, end), value in targets:
            evidence.append({
                "field": field,
                "value": value,
                "document_id": document_id,
                "locator": {
                    "kind": "char_span",
                    "start": start,
                    "end": end,
                    "source_path": None,  # filled by extract_fixture_record
                },
                "quote": text[start:end],
            })
    return evidence


def verify_evidence(
    text: str,
    evidence: dict,
    expected_document_id: str | None = None,
) -> list[str]:
    """Verify ONE field-evidence object against the source text.

    D02-T04 contract
      input : the source text, one evidence object, and (optionally) the
              document id the caller expects this evidence to belong to
      output: a NEW list of problem codes; [] means VERIFIED. A non-empty
              list must be shown VISIBLY as invalid evidence (see
              evidence_status) - never silently dropped or auto-repaired.
      checks: - required keys: field, value, document_id, locator, quote
              - the quote occurs in the text (a changed digit ->
                "quote_not_found")
              - the observed span really holds the quote (text[start:end]
                == quote, else "locator_does_not_match_quote")
              - document ids match when the caller supplies the expected id
                (mismatch -> "document_id_mismatch")

    HONEST LIMIT (documented on purpose): this proves the quote exists in
    the SOURCE TEXT we were given. If that text came from OCR or a manual
    transcription, it may FAITHFULLY reproduce a misread of the original
    image - verification proves traceability to our source text, NOT
    correctness of the original reading.
    """
    if not isinstance(evidence, dict):
        return ["evidence_not_a_dict"]

    problems: list[str] = []
    for key in ("field", "value", "document_id", "locator", "quote"):
        if key not in evidence:
            problems.append(f"missing_key:{key}")
    if "quote" not in evidence or "locator" not in evidence:
        return problems  # cannot check further without quote/locator

    quote = evidence["quote"]
    if not isinstance(quote, str) or quote not in text:
        problems.append("quote_not_found")

    locator = evidence["locator"]
    if (isinstance(locator, dict)
            and isinstance(locator.get("start"), int)
            and isinstance(locator.get("end"), int)):
        start, end = locator["start"], locator["end"]
        if not (0 <= start <= end <= len(text)) or text[start:end] != quote:
            problems.append("locator_does_not_match_quote")
    else:
        problems.append("locator_not_a_char_span")

    if (expected_document_id is not None
            and evidence.get("document_id") != expected_document_id):
        problems.append("document_id_mismatch")

    return problems


def evidence_status(
    text: str,
    evidence: dict,
    expected_document_id: str | None = None,
) -> str:
    """Human-visible verdict for one evidence object: 'verified' or
    'INVALID: <problems>'. Invalid evidence is always displayed, never
    hidden (D02-T04 'mark invalid evidence visibly')."""
    problems = verify_evidence(text, evidence, expected_document_id)
    if not problems:
        return "verified"
    return "INVALID: " + ", ".join(problems)


def extract_fixture_record(record: dict) -> dict:
    """Adapt one DEVELOPMENT fixture record to extract_training_text().

    D02-T02 step 7: maps doc_id -> document_id, passes the record's text to
    the parser, and preserves the record's source metadata beside the result.
    The input record is never mutated.

    Safety: only split == "dev" records are accepted, so a holdout record can
    never flow into the parser even if one were passed by mistake.
    """
    if not isinstance(record, dict):
        raise ValueError("extract_fixture_record expects a fixture dict")
    if record.get("split") != "dev":
        raise ValueError(
            "only split == 'dev' fixture records may be parsed here"
        )
    result = extract_training_text(record.get("text", ""), record.get("doc_id", ""))
    # Source metadata copied (shallow) so provenance survives downstream.
    result["source_metadata"] = {
        key: (dict(record[key]) if key == "source" else record[key])
        for key in ("split", "source", "policy_id")
        if key in record
    }
    # D02-T04: fill the ACTUAL file path behind this fixture's text into
    # every evidence locator (no page number is invented - the fixture
    # declares one, but we never observed a rendered page).
    for entry in result.get("evidence", []):
        entry["locator"]["source_path"] = str(FIXTURES_PATH)
    return result


# ---------------------------------------------------------------------------
# D02-T03 - schema enforcement at the ingestion boundary.
#
# SCHEMA CARD (the canonical shape inside the application):
#   Required : vendor, invoice_number, currency, total
#   Optional : due_date, document_id, lines, evidence
#   Rules    : - total is a decimal STRING at the input boundary AND its
#                decimal format is enforced HERE (D02-T07 fix): a present
#                total must match [0-9]+(.[0-9]{1,2})? - otherwise a
#                totals-only document (no arithmetic cross-check) could
#                pass every gate with an unreadable total like "590,00"
#              - truly absent optional fields use None (never "", never 0)
#              - Day 1's "supplier" is renamed to canonical "vendor" ONCE,
#                at this boundary; both names are never carried through
#   Note     : "tax" is not part of this card - it is kept as a separate
#              arithmetic input for compute_total() (D02-T05).
# ---------------------------------------------------------------------------

# Canonical string-typed fields of the schema card.
CANONICAL_STRING_FIELDS: tuple[str, ...] = (
    "vendor", "invoice_number", "currency", "total",
)


def validate_types(record: dict) -> list[str]:
    """Type-check the canonical fields. Returns a list of problems; an empty
    list means the record PASSES this gate. Callers must treat a non-empty
    list as a rejection (the record does not proceed to extraction/arithmetic).

    D02-T03 contract:
      - vendor / invoice_number / currency / total: a present value must be
        a str (the task's examples: a list as vendor and a dict as total are
        rejected).
      - absence is NOT a type error here - missing_fields() reports absent /
        None / blank keys separately. Presence vs type are different gates:
        `total: 0` is PRESENT for missing_fields but a TYPE error here
        (0 is not a boundary string).
      - numeric values are never coerced: no str(0), no silent fixing.
      - UNKNOWN METADATA HANDLING: keys outside the canonical fields (for
        example policy_id, or any extra observation) are PRESERVED exactly as
        they are and are NOT type-checked. This schema only claims authority
        over the fields listed on the card; metadata is opaque here - it is
        never deleted, renamed or defaulted by this function.
      - DECIMAL FORMAT (added by D02-T07 after the case-5 failure): when a
        present `total` IS a string, it must also be a boundary decimal
        string - [0-9]+ with an optional .[0-9]{1,2}. Without this check a
        totals-only document ("Total: 590,00") passed every gate, because
        extraction keeps strings by design and compare_totals only runs when
        line items exist. The TYPE check still runs first, so a dict/int
        total keeps its original "expected string" message; the format check
        applies only to string values, and absence is still not an error
        here (missing_fields owns presence).
    """
    if not isinstance(record, dict):
        raise TypeError(
            f"validate_types expects a dict, got {type(record).__name__}"
        )
    problems: list[str] = []
    for key in CANONICAL_STRING_FIELDS:
        if key not in record or record[key] is None:
            continue  # absence is missing_fields' business, not a type error
        if not isinstance(record[key], str):
            problems.append(
                f"{key}: expected string, got {type(record[key]).__name__}"
            )
            continue  # wrong type reported; format of a non-str is meaningless
        # D02-T07: `total` must be a readable boundary decimal string.
        if key == "total" and re.fullmatch(
            r"[0-9]+(\.[0-9]{1,2})?", record[key]
        ) is None:
            problems.append(
                f"total: not a valid decimal string: {record[key]!r}"
            )
    return problems


def map_supplier_to_vendor(record: dict) -> tuple[dict, list[str]]:
    """Rename Day 1 'supplier' to canonical 'vendor' at the ingestion boundary.

    D02-T03: the application uses ONE canonical name from here on. Returns
    (new_record, warnings); the input dict is never mutated.
      - supplier only        -> vendor set to the TRIMMED supplier value,
                                warning "renamed_supplier_to_vendor"
      - supplier + vendor, equal -> merged (supplier dropped), same warning
      - supplier + vendor, DIFFERENT -> handled EXPLICITLY: the canonical
                                'vendor' value is kept in the record (both
                                names are never carried through) and warning
                                "supplier_vendor_conflict: supplier=... vendor=..."
                                records BOTH raw values so a human can
                                resolve it - the supplier value is never
                                dropped without a trace.
      - supplier: None       -> dropped (a None carries no fact)
      - no supplier          -> record returned unchanged (a copy)
    """
    if not isinstance(record, dict):
        raise TypeError(
            f"map_supplier_to_vendor expects a dict, got {type(record).__name__}"
        )
    warnings: list[str] = []
    new_record = {k: v for k, v in record.items() if k != "supplier"}

    if "supplier" not in record:
        return new_record, warnings

    supplier = record["supplier"]
    supplier_value = supplier.strip() if isinstance(supplier, str) else supplier
    vendor = record.get("vendor")

    if vendor is None:
        if supplier_value is not None:
            # single source: the canonical key takes the (trimmed) fact
            new_record["vendor"] = supplier_value
            warnings.append("renamed_supplier_to_vendor")
        # supplier: None and no vendor -> nothing to carry, nothing invented
        return new_record, warnings

    vendor_value = vendor.strip() if isinstance(vendor, str) else vendor
    if supplier_value == vendor_value:
        warnings.append("renamed_supplier_to_vendor")  # same fact, one name
    else:
        # explicit conflict: canonical key wins structurally, but both raw
        # values stay visible in the warning for human resolution
        warnings.append(
            f"supplier_vendor_conflict: supplier={supplier_value!r} "
            f"vendor={vendor_value!r}"
        )
    return new_record, warnings
