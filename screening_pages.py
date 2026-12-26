"""Streamlit pages for single screening, bounded CSV screening and session history."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from jobshield_engine import (
    DISCLAIMER, FIELD_LABELS, FIELDS, MAX_CSV_ROWS, MAX_FIELD_CHARS, MODEL_LABEL, SAMPLES,
    VERIFICATION_STEPS, csv_export, inspect_many, join, load_baseline, mapped_fields,
    parse_bulk_input, result_pdf, safe_title, single_text_fields,
)

MODEL_PATH = Path(__file__).resolve().parent / "model" / "model.joblib"
HISTORY = "_js_private_history"
CURRENT = "_js_screen_current"
BULK = "_js_bulk_current"
MAX_HISTORY = 200


@st.cache_resource(show_spinner=False)
def _model(path: str):
    return load_baseline(path)


def _timestamp() -> datetime:
    return datetime.now(timezone.utc).astimezone()


def _privacy() -> None:
    st.caption("Use public ad text only. Uploaded/input text is processed for the current session; no raw advertisement is included in history or bulk exports.")


def _reset_screen() -> None:
    for field in FIELDS:
        st.session_state.pop(f"js_manual_{field}", None)
    st.session_state.pop("js_advertisement", None)
    _clear_result()


def _clear_result() -> None:
    st.session_state.pop(CURRENT, None)


def _clear_history() -> None:
    st.session_state.pop(HISTORY, None)


def _clear_bulk() -> None:
    st.session_state.pop(BULK, None)


def _append_history(result, shown_at: datetime, method: str, *, row_number: int | None = None):
    if result.status == "invalid":
        return
    history = list(st.session_state.get(HISTORY, []))
    # Neutral session labels: even job titles and learned terms can contain personal data.
    history.append({
        "Timestamp": shown_at.isoformat(timespec="seconds"),
        "Label": f"CSV row {row_number}" if row_number is not None else f"Screening {len(history) + 1}" if len(history) < MAX_HISTORY else "Additional screening",
        "Input method": method,
        "Outcome": result.label,
        "Warning count": len(result.warnings),
        "Explanation": result.message,
    })
    st.session_state[HISTORY] = history[-MAX_HISTORY:]


def _contribution_graph(result):
    df = pd.DataFrame(result.terms, columns=["Term", "Contribution"])
    if df.empty:
        st.info("No terms in this input had a nonzero contribution.")
        return
    df["Direction"] = df["Contribution"].map(lambda val: "Toward a flag" if val > 0 else "Away from a flag")
    chart = alt.Chart(df).mark_bar(cornerRadius=2).encode(
        y=alt.Y("Term:N", sort=alt.SortField("Contribution", order="descending"), title=None, axis=alt.Axis(labelLimit=175)),
        x=alt.X("Contribution:Q", title="Change to the signed score (not probability)", scale=alt.Scale(zero=True)),
        color=alt.Color(
            "Direction:N", title=None,
            scale=alt.Scale(domain=["Toward a flag", "Away from a flag"], range=["#B42318", "#0F766E"]),
        ),
        tooltip=[alt.Tooltip("Term:N"), alt.Tooltip("Direction:N"), alt.Tooltip("Contribution:Q", format="+.6f")],
    ).properties(height=max(130, 24 * len(df)))
    st.altair_chart(chart, width="stretch")
    with st.expander("Accessible table and score reconciliation"):
        st.dataframe(df, hide_index=True, width="stretch")
        st.write(
            f"Intercept **{result.intercept:+.6f}** + all active-term contributions "
            f"**{result.total_contribution:+.6f}** = signed SVM decision score "
            f"**{result.score:+.6f}** (rounded independently)."
        )
        st.caption(f"The chart shows up to six terms in each direction. Other terms together contributed {result.remainder:+.6f}. The score is not calibrated as a probability.")


def _render_result(result, timestamp: datetime):
    if result.status == "flagged":
        st.warning(f"**{result.label}.** {result.message}")
    elif result.status == "no_flag":
        st.info(f"**{result.label}.** {result.message}")
    else:
        st.warning(result.message)
    if result.status != "invalid":
        st.caption(f"{MODEL_LABEL} · {result.recognized_features:,} active features")
        st.subheader("Terms influencing the decision")
        st.write("Bars show how the fitted model used these words or phrases. A term is not evidence that the advertiser committed fraud.")
        _contribution_graph(result)
    st.subheader("Independent wording checks")
    st.caption("Transparent rules flag matching phrases for review. They do not change the model prediction and may match legitimate discussion of a topic.")
    if result.warnings:
        for label in result.warnings:
            st.write("• " + label)
    else:
        st.write("No listed warning phrases matched. This does not guarantee safety.")
    if result.status != "invalid":
        with st.expander("How to verify the advertisement"):
            for i, step in enumerate(VERIFICATION_STEPS, 1):
                st.write(f"{i}. {step}")
            st.write(DISCLAIMER)
        st.download_button(
            "Download screening report (PDF)", data=result_pdf(result, timestamp),
            file_name="JobShield_Screening_Report.pdf", mime="application/pdf",
            key="js_pdf_download", on_click="ignore",
        )
        st.button("Analyze another advertisement", on_click=_reset_screen, key="js_new_ad")
    st.button("Clear result", on_click=_clear_result, key="js_clear_result")


def _try_model():
    try:
        return _model(str(MODEL_PATH))
    except FileNotFoundError:
        st.error("The verified JobShield model file is missing. Re-extract the complete package and try again.")
    except (RuntimeError, ValueError, OSError) as err:
        st.error(f"The verified JobShield model could not be loaded. {err}")
    except Exception:
        st.error("The verified JobShield model could not be loaded with this installation. Check the package instructions and reinstall its pinned dependencies.")
    return None


def render_screening():
    st.title("Job screening")
    st.write("Screen one advertisement for language patterns that the model associated with fraud.")
    st.caption(DISCLAIMER)
    mode = st.radio(
        "Input method", ("Paste complete advertisement", "Manual entry", "Built-in demonstration"),
        horizontal=True, key="js_screen_mode", on_change=_clear_result,
    )
    if mode == "Paste complete advertisement":
        body = st.text_area(
            "Complete advertisement", height=250, max_chars=MAX_FIELD_CHARS,
            placeholder="Paste public job advertisement text here.", key="js_advertisement",
        )
        fields = single_text_fields(body)
        st.caption("The entire paste is treated as the description. For a structured comparison, enter the five fields separately.")
    elif mode == "Manual entry":
        fields = tuple(
            (st.text_input if field == "title" else st.text_area)(
                FIELD_LABELS[field], max_chars=MAX_FIELD_CHARS, key=f"js_manual_{field}",
            )
            for field in FIELDS
        )
    else:
        sample = st.selectbox("Select an example", list(SAMPLES), key="js_sample_selector", on_change=_clear_result)
        fields = SAMPLES[sample]
        st.caption("Fictional examples are provided for demonstration. Their real-world labels are unknown.")
        with st.expander("Read the example", expanded=True):
            for key, value in zip(FIELDS, fields):
                st.text(f"{FIELD_LABELS[key]}: {value or '(not provided)'}")
    combined = join(fields)
    st.caption(f"{len(combined.split()):,} words · {sum(map(len, fields)):,} characters before cleaning")
    left, right = st.columns([1, 1])
    with left:
        analyze = st.button("Analyze advertisement", type="primary", key="js_analyze_ad")
    with right:
        st.button("Reset form", key="js_reset_screen", on_click=_reset_screen)
    if analyze:
        _clear_result()
        if not combined:
            st.warning("Enter some job advertisement text before analysis.")
        elif len(combined.split()) < 8:
            st.warning("Add more descriptive text: at least eight words are needed.")
        else:
            model = _try_model()
            if model is not None:
                try:
                    with st.spinner("Screening advertisement…"):
                        result = inspect_many(model, [fields])[0]
                    timestamp = _timestamp()
                    st.session_state[CURRENT] = (result, timestamp)
                    _append_history(result, timestamp, mode)
                except (ValueError, RuntimeError):
                    st.error("Screening stopped because model or input validation failed. No prediction was recorded.")
    if CURRENT in st.session_state:
        result, timestamp = st.session_state[CURRENT]
        st.divider()
        st.caption("Last submitted result. Changes to the input do not apply until you analyze it again.")
        _render_result(result, timestamp)
    _privacy()


def _default_mapping(field: str, columns: tuple[str, ...]) -> str | None:
    aliases = {
        "title": ("job_title", "position", "position_title"),
        "company_profile": ("company", "employer_profile", "about_company"),
        "description": ("job_description", "body", "details"),
        "requirements": ("job_requirements", "qualifications"),
        "benefits": ("job_benefits", "perks"),
    }
    by_key = {str(x).casefold().replace(" ", "_").replace("-", "_"): x for x in columns}
    return next((by_key[x] for x in (field,) + aliases[field] if x in by_key), None)


def _preview_csv(bulk, mapping):
    indexes = {FIELD_LABELS[key]: bulk.headers.index(col) for key, col in mapping.items() if col is not None}
    rows = []
    for i, row in enumerate(bulk.rows[:5], 1):
        summary = {"Row": i, "Column count": "Valid" if row is not None else "Invalid"}
        if row is not None:
            for label, j in indexes.items():
                summary[label] = safe_title(row[j]) if row[j].strip() else "(empty)"
        rows.append(summary)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Preview shows the first five data records. Text is shortened and common contact details are redacted. Duplicate ads are processed as entered.")


def render_bulk():
    st.title("Bulk analysis")
    st.write("Screen a batch of job advertisements from one CSV. Missing text is treated as blank; underspecified rows are reported, not guessed.")
    st.caption(f"UTF-8 CSV · 5 MiB or less · up to {MAX_CSV_ROWS:,} records")
    templates = st.columns(2)
    with templates[0]:
        st.download_button(
            "Five-field CSV template",
            csv_export(FIELDS, [SAMPLES["Sample A — data analyst"]]),
            "JobShield_Structured_Template.csv", mime="text/csv", key="js_template_structured", on_click="ignore",
        )
    with templates[1]:
        st.download_button(
            "One-column CSV template",
            csv_export(["advertisement"], ["A small team seeks a data analyst to review reports, check metrics and communicate findings."]),
            "JobShield_Advertisement_Template.csv", mime="text/csv", key="js_template_paste", on_click="ignore",
        )
    upload = st.file_uploader(
        "CSV file", type=["csv"], accept_multiple_files=False, max_upload_size=5, key="js_bulk_upload", on_change=_clear_bulk,
        help="Do not upload confidential ads, credentials, banking data, or identity documents.",
    )
    if upload is None:
        st.info("Choose a CSV and inspect the preview before starting.")
        _privacy()
        return
    try:
        data = upload.getvalue()
        bulk = parse_bulk_input(data, upload.name)
    except ValueError as err:
        st.warning(str(err))
        return
    input_id = hashlib.sha256(data).hexdigest()
    modes = ("Five-field mapping", "One advertisement column")
    mode = st.radio("CSV layout", modes[::-1] if len(bulk.headers) == 1 else modes, key=f"js_bulk_mode_{input_id}", horizontal=True, on_change=_clear_bulk)
    if mode == "One advertisement column":
        aliases = ("advertisement", "ad", "description", "text", "job_ad")
        default = next((x for x in bulk.headers if x.lower().replace(" ", "_") in aliases), bulk.headers[0])
        mapping = {
            "description": st.selectbox(
                "Column with the whole advertisement", bulk.headers, index=bulk.headers.index(default), key=f"js_bulk_ad_{input_id}", on_change=_clear_bulk,
            )
        }
    else:
        columns = [None, *bulk.headers]
        mapping = {}
        for field in FIELDS:
            default = _default_mapping(field, bulk.headers)
            mapping[field] = st.selectbox(
                FIELD_LABELS[field], columns, index=columns.index(default), key=f"js_bulk_map_{field}_{input_id}",
                format_func=lambda c: "(not mapped)" if c is None else c, on_change=_clear_bulk,
            )
    st.subheader("Upload preview")
    _preview_csv(bulk, mapping)
    try:
        records = mapped_fields(bulk, mapping)
    except ValueError as err:
        st.warning(str(err))
        return
    if st.button("Run bulk screening", type="primary", key="js_bulk_analyze"):
        _clear_bulk()
        model = _try_model()
        if model is None:
            return
        progress = st.progress(0, text="Preparing input records…")
        eligible = [record for record in records if record is not None]
        try:
            analyzed = iter(inspect_many(model, eligible, include_terms=False, progress=lambda done, total: progress.progress(done / total, text=f"Screened {done:,} of {total:,} aligned CSV records.")))
        except (ValueError, RuntimeError):
            progress.empty()
            st.error("Bulk screening stopped because model or input validation failed. The batch was not saved.")
            return
        stamp = _timestamp()
        rows = []
        for i, record in enumerate(records, 1):
            if record is None:
                rows.append((i, "Invalid", 0, "Record does not have the same number of fields as the header."))
                continue
            result = next(analyzed)
            state = {"flagged": "Flagged", "no_flag": "No flag", "invalid": "Invalid"}[result.status]
            rows.append((i, state, len(result.warnings), result.message))
            _append_history(result, stamp, mode, row_number=i)
        progress.progress(1.0, text="Batch complete.")
        st.session_state[BULK] = (input_id, rows)
    if BULK in st.session_state and st.session_state[BULK][0] == input_id:
        rows = st.session_state[BULK][1]
        st.subheader("Batch results")
        summary = st.columns(4)
        for col, label, val in zip(summary, ["Total records", "Flagged", "No flag", "Invalid"], [len(rows), *(sum(r[1] == label for r in rows) for label in ("Flagged", "No flag", "Invalid"))]):
            col.metric(label, f"{val:,}")
        statuses = st.multiselect("Filter outcomes", ["Flagged", "No flag", "Invalid"], key="js_bulk_outcomes")
        query = st.text_input("Search rows or status messages", key="js_bulk_search").casefold().strip()
        visible = [row for row in rows if (not statuses or row[1] in statuses) and (not query or any(query in str(v).casefold() for v in row))]
        labels = ["Data row", "Outcome", "Warning count", "Screening note"]
        if not visible:
            st.info("No results match the current filters.")
        else:
            st.dataframe(pd.DataFrame(visible, columns=labels), hide_index=True, width="stretch")
        st.download_button(
            "Download all batch results (CSV)", csv_export(labels, rows),
            "JobShield_Bulk_Results.csv", mime="text/csv", key="js_bulk_export", on_click="ignore",
        )
    _privacy()


def render_history():
    st.title("Prediction history")
    st.write("Review screened records from this active session. The last 200 completed predictions are retained in memory, not written to a database.")
    history = st.session_state.get(HISTORY, [])
    if not history:
        st.info("No completed screenings in this session.")
        return
    fields = ("Timestamp", "Label", "Input method", "Outcome", "Warning count", "Explanation")
    labels = ("Potential Fraud Detected", "No Fraud Flag Detected")
    filters = st.multiselect("Filter by outcome", labels, key="js_history_outcomes")
    query = st.text_input("Search session records", key="js_history_search").casefold().strip()
    shown = [
        r for r in reversed(history)
        if (not filters or r["Outcome"] in filters) and (not query or any(query in str(x).casefold() for x in r.values()))
    ]
    st.caption(f"Showing {len(shown):,} of {len(history):,} records.")
    if not shown:
        st.info("No records match the current filters.")
    else:
        st.dataframe(pd.DataFrame(shown).drop(columns="Explanation"), hide_index=True, width="stretch")
        index = st.selectbox(
            "View a result", range(len(shown)),
            format_func=lambda i: f"{shown[i]['Label']} · {shown[i]['Timestamp']} · {shown[i]['Outcome']}",
            key="js_history_row",
        )
        if index is not None:
            entry = shown[index]
            st.info(f"**{entry['Outcome']}**. {entry['Explanation']} Rule indicators: {entry['Warning count']}.")
    a, b = st.columns(2)
    with a:
        st.download_button(
            "Download session history (CSV)", csv_export(fields, [[r[f] for f in fields] for r in reversed(history)]),
            "JobShield_Session_History.csv", mime="text/csv", key="js_history_export", on_click="ignore",
        )
    with b:
        st.button("Clear history", key="js_history_clear", on_click=_clear_history)
    _privacy()
