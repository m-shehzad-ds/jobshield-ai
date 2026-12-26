"""Model-preserving JobShield screening and privacy-minimized exports.

This module never trains a model or accepts an uploaded model artifact. The only
runtime model is the bundled, integrity-checked scikit-learn 1.6.1 baseline.
"""
from __future__ import annotations

import csv
import html
import io
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

FIELDS = ("title", "company_profile", "description", "requirements", "benefits")
FIELD_LABELS = dict(zip(FIELDS, ("Job title", "Company profile", "Job description", "Requirements", "Benefits")))
MODEL_LABEL = "Linear SVM (C = 1) with TF-IDF"
MAX_FIELD_CHARS = 25_000  # Same per-field cap as the original interface.
MAX_AD_CHARS = MAX_FIELD_CHARS * len(FIELDS)
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 1_000
DISCLAIMER = "Research screening aid. A model flag is not proof of fraud; no flag does not verify an employer."
VERIFICATION_STEPS = (
    "Find the role independently on the employer’s official careers site.",
    "Verify the recruiter through a known public contact channel, not details supplied only in the ad.",
    "Do not pay recruitment fees or send banking or identity information before independently verifying the employer and process.",
)
# Exact original inputs, including both original demonstration examples.
SAMPLES = {
    "Sample A — data analyst": (
        "Data Analyst",
        "Our analytics team builds reporting tools for retailers.",
        "Work with engineers to build SQL dashboards, validate data and present findings to product managers.",
        "Two years of experience using Python and SQL.",
        "Health insurance and paid vacation.",
    ),
    "Sample B — work from home": (
        "Work from home",
        "",
        "Earn $5000 weekly working from home. No experience necessary. Immediate start. Send your bank details and pay a registration fee to receive your equipment.",
        "Must have a computer and internet access.",
        "Flexible hours",
    ),
    "Sample C — community events": (
        "Community Events Coordinator", "A local library consortium runs community programs.",
        "Coordinate evening events, book venues, prepare event notices, and track attendance with volunteers.",
        "Explain how you coordinated an event. An interview with the program manager follows.",
        "Travel between branches is reimbursed subject to policy.",
    ),
    "Sample D — software support": (
        "Junior Software Support", "A small team maintains inventory software for independent shops.",
        "Triage support requests, reproduce issues, and maintain internal troubleshooting notes with a mentor.",
        "Share one example of a technical problem you solved. Successful applicants complete a supervised exercise.",
        "Hybrid work and access to a training budget.",
    ),
    "Sample E — remote catalog work": (
        "Remote Catalog Assistant", "",
        "Format product descriptions for an online storefront. Posting asks applicants to message a recruiter directly and send an identity photo before a call.",
        "Basic spreadsheet skills and reliable internet.", "Schedule determined at onboarding.",
    ),
}


@dataclass(frozen=True)
class WarningIndicator:
    code: str
    label: str
    pattern: re.Pattern[str]


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


# Rules report wording, not truth or intent. Negation/pragmatics require human review.
RULES = (
    WarningIndicator("fees", "Recruitment, training or equipment fee wording", _rx(r"\b(?:(?:registration|recruitment|application|training|equipment|processing|membership|activation) fees?|refundable (?:security )?deposit|up[ -]?front (?:fees?|payments?))\b")),
    WarningIndicator("request_money", "Request to send or transfer money", _rx(r"\b(?:send|transfer|wire|deposit|pay)\b(?:\W+\w+){0,4}\W+\b(?:money|fees?|payments?|funds|deposit|charges?)\b")),
    WarningIndicator("guarantee", "Guaranteed earnings language", _rx(r"\b(?:guaranteed (?:earnings?|income|profits?|returns?|\$[\d,.]+)|(?:earn|make)\b.{0,25}\bguaranteed|earn\s+\$[\d,.]+\s+(?:daily|weekly))\b")),
    WarningIndicator("bank", "Bank account or payment credential wording", _rx(r"\b(?:bank(?:ing)? (?:details|credentials|information|account number)|routing number|payment credentials|card (?:number|details)|cvv|otp)\b")),
    WarningIndicator("instant", "Immediate hiring or no-interview wording", _rx(r"\b(?:hired on the spot|no interview(?:s| required)?|(?:hire|hired|hiring) immediately|instant hire|immediate (?:start|hiring))\b")),
    WarningIndicator("urgency", "Pressure to act quickly", _rx(r"\b(?:act now|respond within (?:an hour|\d+ hours?)|offer expires today|send (?:it )?immediately|offer ends today|limited slots)\b")),
    WarningIndicator("identity", "Request for sensitive identity information", _rx(r"\b(?:ssn|social security number|passport (?:number|scan|photo|copy)|(?:identity|id) (?:number|photo|scan|copy)|cnic(?: number| photo| scan)?|government[ -]issued id)\b")),
    WarningIndicator("payment", "Unusual payment arrangement wording", _rx(r"\b(?:gift card(?:s| codes?)?|bitcoin|cryptocurrency|cash (?:a|the) che(?:ck|que)|(?:reship|re-ship) packages|receive and forward payments?)\b")),
)


@dataclass(frozen=True)
class ScreeningResult:
    status: str
    title: str
    message: str
    word_count: int
    char_count: int
    recognized_features: int
    score: float | None = None
    intercept: float | None = None
    total_contribution: float | None = None
    remainder: float | None = None
    terms: tuple[tuple[str, float], ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return {
            "flagged": "Potential Fraud Detected",
            "no_flag": "No Fraud Flag Detected",
            "invalid": "Not screened",
        }[self.status]


def clean(value: object) -> str:
    """Identical to original train.clean for string inputs (app/CSV supply strings)."""
    return " ".join(re.sub("<[^>]+>", " ", html.unescape(str(value))).lower().split())


def join(values: Sequence[object]) -> str:
    """Preserve original field order and whitespace, including between empty fields."""
    return " ".join(clean(value) for value in values).strip()


def make_fields(values: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(str(values.get(key) or "") for key in FIELDS)


def single_text_fields(advertisement: str) -> tuple[str, ...]:
    """Map unstructured input to description only. No inferred segmentation."""
    return ("", "", advertisement, "", "")


def safe_title(title: str) -> str:
    """Use a bounded label and omit common contact strings in reports."""
    label = " ".join(re.sub(r"<[^>]*>", " ", html.unescape(title)).split())
    label = re.sub(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.\w+", "[contact removed]", label, flags=re.I)
    label = re.sub(r"(?<!\d)\+?\d[\d()\s.-]{6,}\d(?!\d)", "[number removed]", label)
    return (label[:117] + "…") if len(label) > 120 else label or "Untitled advertisement"


def load_baseline(model_path: Path | str):
    """Load only the root release's SHA-256-checked, allowlisted baseline."""
    from safe_model import load_verified_model

    return load_verified_model(Path(model_path))


def rule_findings(text: str) -> tuple[str, ...]:
    return tuple(rule.label for rule in RULES if rule.pattern.search(text))


def inspect_many(
    model,
    records: Sequence[Sequence[str]],
    *,
    include_terms: bool = True,
    progress: Callable[[int, int], None] | None = None,
    chunk_size: int = 64,
) -> list[ScreeningResult]:
    """Vectorize and screen ordered rows; a row-validation issue cannot fail other rows."""
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive.")
    if not records:
        return []
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    if list(classifier.classes_) != [0, 1] or classifier.coef_.shape[0] != 1:
        raise ValueError("Expected a binary Linear SVM with fraud label 1.")
    coef = np.asarray(classifier.coef_[0], dtype=float)
    feature_names = vectorizer.get_feature_names_out() if include_terms else None
    intercept = float(classifier.intercept_[0])
    results: list[ScreeningResult] = []

    for start in range(0, len(records), chunk_size):
        batch = records[start : start + chunk_size]
        staged = []
        texts = []
        for values in batch:
            if len(values) != len(FIELDS) or not all(isinstance(value, str) for value in values):
                raise ValueError("Each input row must supply exactly five text fields.")
            title = safe_title(values[0])
            # Size validation uses raw characters, before normalization or any rules.
            chars = sum(len(value) for value in values)
            if any(len(value) > MAX_FIELD_CHARS for value in values) or chars > MAX_AD_CHARS:
                staged.append(ScreeningResult("invalid", title, "At least one field exceeds the 25,000-character limit.", 0, chars, 0))
                continue
            text = join(values)
            words = len(text.split())
            warnings = rule_findings(text)
            if not text:
                staged.append(ScreeningResult("invalid", title, "Enter some job advertisement text before analysis.", words, chars, 0, warnings=warnings))
            elif words < 8:
                staged.append(ScreeningResult("invalid", title, "Add more descriptive text: at least eight words are needed.", words, chars, 0, warnings=warnings))
            else:
                staged.append((len(texts), title, words, chars, warnings))
                texts.append(text)

        if texts:
            transformed = vectorizer.transform(texts).tocsr()
            scores = np.asarray(classifier.decision_function(transformed)).reshape(-1)
            flags = classifier.predict(transformed)
        for item in staged:
            if isinstance(item, ScreeningResult):
                results.append(item)
                continue
            i, title, words, chars, warnings = item
            z = transformed.getrow(i)
            if z.nnz < 3:
                results.append(ScreeningResult("invalid", title, "Too few recognizable terms in the model vocabulary to screen this text.", words, chars, z.nnz, warnings=warnings))
                continue
            weights = coef[z.indices] * z.data
            total = float(weights.sum())
            score = float(scores[i])
            if not math.isclose(intercept + total, score, rel_tol=1e-9, abs_tol=1e-10):
                raise RuntimeError("Linear SVM contributions do not reconcile with the decision score.")
            terms: list[tuple[str, float]] = []
            if include_terms:
                pos = sorted((j for j, val in enumerate(weights) if val > 0), key=lambda j: (-weights[j], str(feature_names[z.indices[j]])))[:6]
                neg = sorted((j for j, val in enumerate(weights) if val < 0), key=lambda j: (weights[j], str(feature_names[z.indices[j]])))[:6]
                terms = [(str(feature_names[z.indices[j]]), float(weights[j])) for j in pos + neg]
            message = "Review this advertisement carefully." if flags[i] else "Employer identity remains unverified."
            results.append(ScreeningResult(
                "flagged" if flags[i] else "no_flag", title, message, words, chars, z.nnz,
                score, intercept, total, total - sum(value for _, value in terms), tuple(terms), warnings,
            ))
        if progress:
            progress(start + len(batch), len(records))
    return results


@dataclass(frozen=True)
class BulkInput:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...] | None, ...]


def parse_bulk_input(data: bytes, filename: str) -> BulkInput:
    if Path(filename).suffix.lower() != ".csv":
        raise ValueError("Select a .csv file.")
    if not data:
        raise ValueError("The CSV is empty.")
    if len(data) > MAX_CSV_BYTES:
        raise ValueError("The CSV exceeds the 5 MiB upload limit.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Use a UTF-8 encoded CSV (UTF-8 BOM is also accepted).") from None
    if "\x00" in text:
        raise ValueError("This file contains binary data, not plain CSV.")
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        raw_headers = next(reader, ())
        headers = tuple(x.strip() for x in raw_headers)
        if not headers or not all(headers) or len(headers) > 40 or any(len(x) > 120 for x in headers):
            raise ValueError("Provide 1–40 nonempty, short column headers in the first CSV row.")
        if len({x.casefold() for x in headers}) != len(headers):
            raise ValueError("Column names must be unique.")
        rows = []
        for row in reader:
            if len(rows) == MAX_CSV_ROWS:
                raise ValueError(f"An upload can contain at most {MAX_CSV_ROWS:,} data rows.")
            rows.append(tuple(row) if len(row) == len(headers) else None)
        if not rows:
            raise ValueError("The CSV has headers but no data rows.")
    except csv.Error:
        raise ValueError("The CSV has malformed quoting or exceeds the permitted field size.") from None
    return BulkInput(headers, tuple(rows))


def mapped_fields(data: BulkInput, mapping: Mapping[str, str | None]) -> list[tuple[str, ...] | None]:
    """Allow intentionally unmapped fields while enforcing an unambiguous mapping."""
    selected = [v for v in mapping.values() if v is not None]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Map at least one field, and do not reuse a CSV column.")
    if set(mapping) - set(FIELDS) or not set(selected).issubset(data.headers):
        raise ValueError("The selected columns no longer match the upload.")
    indices = {name: data.headers.index(col) for name, col in mapping.items() if col is not None}
    return [None if row is None else tuple(row[indices[k]] if k in indices else "" for k in FIELDS) for row in data.rows]


def csv_export(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> bytes:
    """Export without executing formulas when a CSV is opened in a spreadsheet."""
    def cell(value: object):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow([cell(h) for h in headers])
    writer.writerows([cell(v) for v in row] for row in rows)
    return stream.getvalue().encode("utf-8-sig")


def result_pdf(result: ScreeningResult, timestamp: datetime) -> bytes:
    """Create an actual PDF, omitting original advertising text and contact details."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    def basic(s: str) -> str:
        return html.escape(s.encode("cp1252", errors="replace").decode("cp1252"))

    out = io.BytesIO()
    doc = SimpleDocTemplate(
        out, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=17 * mm, bottomMargin=19 * mm,
        title="JobShield | Advertisement screening report", author="JobShield research project",
    )
    navy, teal, slate, line = map(colors.HexColor, ("#0F172A", "#0F766E", "#334155", "#CBD5E1"))
    base = ParagraphStyle("Paragraph", fontName="Helvetica", fontSize=10, leading=15, textColor=slate, alignment=TA_LEFT)
    caption = ParagraphStyle("Caption", parent=base, fontSize=8.5, leading=12)
    title = ParagraphStyle("Title", parent=base, textColor=navy, fontSize=23, leading=28, fontName="Helvetica-Bold")
    section = ParagraphStyle("Heading", parent=base, textColor=teal, fontSize=11, leading=15, fontName="Helvetica-Bold")
    items = [
        Paragraph("JOBSHIELD  /  SCREENING REPORT", section), Spacer(1, 5 * mm),
        Paragraph(basic(result.label), title), Spacer(1, 3 * mm),
        Paragraph(basic(result.message), base), Spacer(1, 6 * mm),
        Paragraph("<b>Job title:</b> " + basic(result.title), base),
        Paragraph("<b>Screened:</b> " + basic(timestamp.isoformat(timespec="seconds")), base),
        Paragraph("<b>Model:</b> " + basic(MODEL_LABEL), base),
        Spacer(1, 5 * mm), Paragraph("Why the model responded this way", section),
        Paragraph("Positive values push the model toward a flag; negative values push it away. They are not probabilities or proof.", caption),
    ]
    if result.terms and result.score is not None:
        table_rows: list[list[object]] = [["Influential term", "Signed contribution"]]
        table_rows += [[Paragraph(basic(term), base), f"{val:+.5f}"] for term, val in result.terms]
        table = Table(table_rows, colWidths=[104 * mm, 55 * mm], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
            ("LINEBELOW", (0, -1), (-1, -1), 0.6, line), ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        items += [Spacer(1, 2 * mm), table, Spacer(1, 2 * mm), Paragraph(
            f"Intercept {result.intercept:+.5f} plus all term contributions {result.total_contribution:+.5f} "
            f"equals signed decision score {result.score:+.5f} (rounded separately).", caption)]
    else:
        items += [Paragraph("No model explanation is available because this input was not screened.", base)]
    items += [Spacer(1, 4 * mm), Paragraph("Separate keyword-based warning indicators", section)]
    items += [Paragraph(basic(s), base) for s in result.warnings] or [Paragraph("No listed warning wording matched. This is not an assurance of safety.", base)]
    items += [Spacer(1, 4 * mm), Paragraph("Suggested checks", section)]
    items += [Paragraph(f"{i}. {basic(s)}", base) for i, s in enumerate(VERIFICATION_STEPS, 1)]
    items += [Spacer(1, 4 * mm), Paragraph(basic(DISCLAIMER), caption)]

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(line)
        canvas.line(20 * mm, 15 * mm, 190 * mm, 15 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(slate)
        canvas.drawString(20 * mm, 10 * mm, "JobShield  /  Research prototype")
        canvas.drawRightString(190 * mm, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(items, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()
