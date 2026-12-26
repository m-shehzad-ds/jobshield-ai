"""Read-only JobShield analytics, model education, and about pages.

The dashboard uses exactly the evidence files packaged with the frozen
3,146-row holdout. It never calls fit(), loads pickle/joblib, or processes
user-uploaded advertisements. A caller may pass an already loaded, trusted
fitted pipeline to display global feature coefficients.
"""
from __future__ import annotations

import hashlib
import html
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

BASE = Path(__file__).resolve().parent
FIELDS = ("title", "company_profile", "description", "requirements", "benefits")
MODEL_NAMES = {
    "SVM 1": "Linear SVM · C=1",
    "SVM 4": "Linear SVM · C=4",
    "Logistic 1": "Logistic regression · C=1",
    "Logistic 4": "Logistic regression · C=4",
    "NB 0.01": "Naive Bayes · α=0.01",
    "NB 0.1": "Naive Bayes · α=0.1",
}
FRAUD = "#B45309"
LEGIT = "#087C73"
NAVY = "#14283F"
GRID = "#E2E8F0"
DATASET = "https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction"
DISCLAIMER = (
    "JobShield is a research screening aid. It flags text patterns, not employers. "
    "A result is not proof of fraud or a guarantee of safety."
)


def _source(base, name):
    for directory in ("artifacts", "data", ""):
        candidate = base / directory / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Required evidence file not found: {name}")


def _clean(value):
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(str(value))).lower().split())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def evidence(base=BASE):
    """Validate and parse the saved artifacts without importing the model."""
    paths = tuple(
        _source(Path(base), name)
        for name in ("results.json", "predictions.csv", "split.csv", "folds.csv",
                     "validation.csv", "fake_job_postings.csv")
    )
    signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
    return _evidence(signature)


@lru_cache(maxsize=3)
def _evidence(signature):
    result_path, pred_path, split_path, fold_path, val_path, dataset_path = [
        Path(item[0]) for item in signature
    ]
    recorded = json.loads(result_path.read_text(encoding="utf-8"))
    pred = pd.read_csv(pred_path)
    split = pd.read_csv(split_path)
    folds = pd.read_csv(fold_path)
    val = pd.read_csv(val_path)
    with dataset_path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    _require(sha256 == recorded["sha256"], "Dataset fingerprint does not match the frozen run.")
    raw = pd.read_csv(dataset_path, usecols=["job_id", *FIELDS, "fraudulent"])
    _require(raw["job_id"].is_unique and split["job_id"].is_unique and pred["job_id"].is_unique,
             "Duplicate job IDs in the evidence files.")
    _require(set(split["split"]) == {"train", "test"}, "Unexpected split label.")
    _require(set(pred["actual"]) == {0, 1} and pred["prediction"].isin([0, 1]).all()
             and np.isfinite(pred["score"]).all(), "Invalid held-out labels or scores.")
    with_split = split.merge(raw[["job_id", "fraudulent", "description"]], on="job_id",
                             how="left", validate="one_to_one", indicator=True)
    _require(with_split["_merge"].eq("both").all(), "Split IDs do not match the data.")
    counts = (with_split.groupby(["split", "fraudulent"]).size().unstack(fill_value=0)
              .reindex(index=["train", "test"], columns=[0, 1], fill_value=0))
    for name in ("train", "test"):
        _require(int(counts.loc[name].sum()) == recorded[name]
                 and int(counts.loc[name, 1]) == recorded[f"{name}_fraud"],
                 "Split size or fraud counts do not match the recorded evidence.")
    seen = with_split.assign(group=with_split["description"].fillna("").map(_clean))
    _require(not set(seen.loc[seen["split"].eq("train"), "group"]) &
             set(seen.loc[seen["split"].eq("test"), "group"]),
             "An identical cleaned description crosses the holdout boundary.")
    test = with_split.loc[with_split["split"].eq("test"), ["job_id", "fraudulent"]]
    _require(len(pred) == len(test) and set(pred["job_id"]) == set(test["job_id"]),
             "Prediction rows do not cover exactly the recorded held-out membership.")
    expected_actual = pred["job_id"].map(test.set_index("job_id")["fraudulent"])
    _require(expected_actual.eq(pred["actual"]).all(), "Held-out actual labels differ from the source data.")
    # Prediction labels, not a threshold changed after seeing holdout outcomes.
    metrics = {
        "accuracy": accuracy_score(pred["actual"], pred["prediction"]),
        "precision": precision_score(pred["actual"], pred["prediction"], zero_division=0),
        "recall": recall_score(pred["actual"], pred["prediction"], zero_division=0),
        "f1": f1_score(pred["actual"], pred["prediction"], zero_division=0),
        "AP": average_precision_score(pred["actual"], pred["score"]),
    }
    matrix = confusion_matrix(pred["actual"], pred["prediction"], labels=[0, 1]).tolist()
    _require(matrix == recorded["matrix"] and
             all(np.isclose(value, recorded[key], rtol=0, atol=1e-9)
                 for key, value in metrics.items()),
             "Recomputed holdout metrics differ from results.json.")
    _require(folds.groupby("model")["fold"].apply(lambda x: set(x) == {1, 2, 3} and len(x) == 3).all(),
             "Cross-validation does not contain three unique folds per model.")
    keys = ["accuracy", "precision", "recall", "f1"]
    means = folds.groupby("model")[keys].mean().sort_values("f1", ascending=False)
    given = val.set_index("model").reindex(means.index)
    _require(set(val["model"]) == set(means.index) and
             np.allclose(means[keys], given[keys], rtol=0, atol=1e-9) and
             means.index[0] == recorded["winner"], "Training-fold means or winning model differ.")
    missing = raw[list(FIELDS)].isna().sum().astype(int).to_dict()
    _require(missing == recorded["missing"], "Original missing-field counts differ.")
    original_counts = raw["fraudulent"].value_counts().to_dict()
    _require(set(original_counts) == {0, 1}, "Unexpected source classes.")
    raw_lengths = (raw[["fraudulent", "description"]]
                   .assign(length=raw["description"].fillna("").str.len())
                   .drop(columns="description"))
    precision, recall, _ = precision_recall_curve(pred["actual"], pred["score"])
    errors = pred.loc[pred["actual"].ne(pred["prediction"])].copy()
    errors["error"] = np.where(errors["actual"].eq(1), "Missed fraud", "False alert")
    return dict(metrics=metrics, matrix=matrix, counts=counts, original=original_counts,
                train=int(counts.loc["train"].sum()), test=int(counts.loc["test"].sum()),
                cleaned_n=len(with_split), missing=missing, comparison=means.reset_index(),
                fold_data=folds, errors=errors, lengths=raw_lengths,
                precision=precision, recall=recall, winner=recorded["winner"], dataset_sha=sha256)


def global_terms(pipeline, n=8):
    """Summarize signed Linear SVM weights from an already loaded pipeline."""
    if pipeline is None:
        return []
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    names = vectorizer.get_feature_names_out()
    coef = np.asarray(classifier.coef_, dtype=float)
    _require(coef.ndim == 2 and coef.shape == (1, len(names)) and
             list(classifier.classes_) == [0, 1] and np.isfinite(coef).all(),
             "Unexpected classifier classes or coefficient dimensions.")
    weights = coef[0]
    positive = np.flatnonzero(weights > 0)
    negative = np.flatnonzero(weights < 0)
    pos = positive[np.argsort(weights[positive], kind="stable")[-n:]][::-1]
    neg = negative[np.argsort(weights[negative], kind="stable")[:n]]
    return [(str(names[i]), float(weights[i])) for i in [*neg, *pos]]


def _chart(fig, title=None, height=370):
    fig.update_layout(
        template="plotly_white", autosize=True, height=height,
        margin={"l": 22, "r": 18, "t": 45 if title else 16, "b": 25},
        title={"text": title, "font": {"size": 17, "color": NAVY}} if title else None,
        font={"family": "Arial, sans-serif", "size": 13, "color": NAVY},
        hoverlabel={"bgcolor": NAVY, "font": {"color": "white"}},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18},
        paper_bgcolor="white", plot_bgcolor="white",
    )
    fig.update_xaxes(gridcolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, automargin=True)
    return fig


def _plot(st, fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "scrollZoom": False})


def _metric_columns(st, metrics):
    sections = [
        [("Accuracy", "accuracy", "Correct predictions across all test advertisements."),
         ("Fraud precision", "precision", "Of the flagged advertisements, the share labeled fraud."),
         ("Fraud recall", "recall", "Of the actual frauds, the share the model flagged.")],
        [("Fraud F1", "f1", "Harmonic mean of fraud precision and recall."),
         ("Average precision", "AP", "Ranking summary from held-out margins, not a probability.")],
    ]
    for section in sections:
        for column, (label, key, help_text) in zip(st.columns(len(section)), section):
            column.metric(label, f"{metrics[key]:.2%}", help=help_text, border=True)


def _held_out(st, go, data):
    st.markdown("### Held-out performance")
    st.caption("The model was selected on training folds. These results are for the saved holdout, not a live upload.")
    _metric_columns(st, data["metrics"])
    mat = np.asarray(data["matrix"])
    tn, fp, fn, tp = [int(i) for i in mat.ravel()]
    st.info(f"Of {tp+fn:,} labeled frauds, the model caught {tp:,} and missed {fn:,}. "
            f"It also flagged {fp:,} legitimate advertisements. Accuracy alone hides this trade-off.")
    labels = ["Legitimate", "Fraudulent"]
    percentage = mat / mat.sum(axis=1, keepdims=True)
    chart = go.Figure(go.Heatmap(
        x=labels, y=labels, z=percentage, text=mat,
        customdata=percentage, colorscale=[[0, "#E8F5F4"], [1, "#6CB7B0"]], showscale=False,
        zmin=0, zmax=1, texttemplate="%{text:,d}", textfont={"size": 15, "color": NAVY},
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{text:,d}"
                      "<br>Share within actual class: %{customdata:.2%}<extra></extra>",
    ))
    chart.update_layout(xaxis_title="Predicted label", yaxis_title="Actual label",
                        yaxis={"autorange": "reversed"})
    _plot(st, _chart(chart, "Confusion matrix · count and class-relative color", 340), "js-confusion")
    with st.expander("Read the confusion matrix as a table"):
        st.table(pd.DataFrame({"Actual": labels, "Predicted legitimate": mat[:, 0],
                               "Predicted fraud": mat[:, 1]}))
    fig = go.Figure(go.Scatter(x=data["recall"], y=data["precision"], mode="lines",
                               line={"color": LEGIT, "width": 3, "shape": "hv"},
                               name="Saved holdout", hovertemplate="Recall: %{x:.1%}<br>Precision: %{y:.1%}<extra></extra>"))
    fig.add_hline(y=(tp + fn) / mat.sum(), line={"color": FRAUD, "dash": "dot"},
                  annotation_text="Fraud prevalence", annotation_position="bottom left")
    fig.update_xaxes(title="Fraud recall", tickformat=".0%", range=[0, 1.03])
    fig.update_yaxes(title="Fraud precision", tickformat=".0%", range=[0, 1.05])
    _plot(st, _chart(fig, "Precision–recall curve · actual saved decision scores"), "js-pr-curve")
    st.caption("The dotted line is the holdout’s positive-class prevalence. The curve shows ranking "
               "as thresholds vary; reported labels use the original model decision rule.")


def _dataset(st, go, data):
    st.markdown("### Dataset and split")
    source, counts = data["original"], data["counts"]
    raw_n = int(sum(source.values()))
    clean_n = int(counts.to_numpy().sum())
    for column, label, count in zip(st.columns(3), ["Source rows", "Rows after cleaning", "Rows removed"],
                                     [raw_n, clean_n, raw_n - clean_n]):
        column.metric(label, f"{count:,}", border=True)
    st.caption(f"Fraud labels are rare: {source[1]:,} of {raw_n:,} in the original file "
               f"({source[1]/raw_n:.2%}). Grouped splitting keeps identical cleaned descriptions together.")
    stages = ["Original", "Cleaned total", "Training", "Held-out"]
    dist = go.Figure()
    for clazz, label, color in [(0, "Legitimate", LEGIT), (1, "Fraudulent", FRAUD)]:
        values = [source[clazz], int(counts[clazz].sum()), *counts[clazz].astype(int).tolist()]
        dist.add_bar(x=stages, y=values, name=label, marker_color=color,
                     hovertemplate="%{x}<br>%{fullData.name}: %{y:,d}<extra></extra>")
    dist.update_layout(barmode="stack", yaxis_title="Advertisements")
    _plot(st, _chart(dist, "Class counts by dataset stage"), "js-dataset-distribution")
    st.caption("Training and held-out are disjoint subsets of the cleaned total. Stages must not be added together.")
    missing = pd.Series(data["missing"]).rename(lambda s: s.replace("_", " ").title()).sort_values()
    m = go.Figure(go.Bar(x=missing.to_numpy(), y=missing.index.tolist(), orientation="h", marker_color=LEGIT,
                          customdata=missing.to_numpy()/raw_n,
                          hovertemplate="%{y}<br>Missing: %{x:,d} (%{customdata:.2%})<extra></extra>"))
    m.update_layout(xaxis_title="Rows with missing values")
    _plot(st, _chart(m, "Missing text before cleaning"), "js-dataset-missing")
    with st.expander("Read dataset group counts and missing fields as tables"):
        st.table(counts.rename(columns={0: "Legitimate", 1: "Fraudulent"}).rename_axis("Split")
                 .reset_index())
        st.table(pd.DataFrame({"Field": missing.index, "Missing rows": missing.to_numpy(),
                               "Source share": (missing / raw_n).map(lambda x: f"{x:.2%}").to_numpy()}))
    lengths = data["lengths"]
    fig = go.Figure()
    for label, color, clazz in [("Legitimate", LEGIT, 0), ("Fraudulent", FRAUD, 1)]:
        vals = lengths.loc[lengths["fraudulent"].eq(clazz), "length"]
        bins = np.arange(0, int(lengths["length"].max()) + 500, 500)
        bins = np.append(bins, bins[-1] + 500)
        frequency, _ = np.histogram(vals, bins)
        fig.add_scatter(x=(bins[:-1] + 250), y=frequency/len(vals), mode="lines",
                        line={"color": color, "width": 3}, name=label, customdata=frequency,
                        hovertemplate="%{x:,.0f} chars (bin midpoint)<br>%{y:.1%} of class"
                                      "<br>%{customdata:,d} ads<extra></extra>")
    fig.update_layout(xaxis_title="Description length (characters; 500-character bins)",
                      yaxis_title="Share within class")
    fig.update_yaxes(tickformat=".0%")
    _plot(st, _chart(fig, "Original description lengths by class"), "js-dataset-length")
    st.caption("Missing descriptions count as 0 characters. Normalizing within each class makes distributions comparable.")


def _validation(st, go, data, model):
    st.markdown("### Model selection")
    st.caption("Three grouped validation folds inside training only; figures below are mean fraud metrics.")
    scores = data["comparison"].copy()
    scores["Model"] = scores["model"].map(lambda p: MODEL_NAMES.get(p, p))
    option = st.selectbox("Validation metric", ["Fraud F1", "Fraud recall", "Fraud precision", "Accuracy"],
                          key="js-compare-metric")
    key = {"Fraud F1": "f1", "Fraud recall": "recall", "Fraud precision": "precision",
           "Accuracy": "accuracy"}[option]
    values = scores.sort_values(key, ascending=True)
    fig = go.Figure(go.Bar(
        x=values[key], y=values["Model"], orientation="h",
        marker_color=[LEGIT if name == data["winner"] else "#6B7F97" for name in values["model"]],
        text=[f"{x:.2%}" for x in values[key]], textposition="inside",
        insidetextfont={"color": "white"},
        hovertemplate="%{y}<br>Mean " + option.lower() + ": %{x:.2%}<extra></extra>"))
    fig.update_xaxes(title="Fold mean", tickformat=".0%", range=[0, 1.03])
    _plot(st, _chart(fig, "Six parameter settings · three model families"), "js-validation-comparison")
    st.markdown(f"**Selected:** {MODEL_NAMES.get(data['winner'], data['winner'])} (highest mean fraud F1).")
    table = scores[["Model","accuracy","precision","recall","f1"]].rename(columns={
        "accuracy":"Accuracy", "precision":"Fraud precision", "recall":"Fraud recall","f1":"Fraud F1"})
    for col in table.columns[1:]:
        table[col] = table[col].map(lambda value: f"{value:.2%}")
    st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("Inspect the 18 source fold results"):
        fold = data["fold_data"].copy()
        fold["model"] = fold["model"].map(lambda p: MODEL_NAMES.get(p, p))
        for col in ["accuracy", "precision", "recall", "f1"]:
            fold[col] = fold[col].map(lambda value: f"{value:.2%}")
        st.dataframe(fold.rename(columns={"model":"Model", "fold":"Fold", "accuracy":"Accuracy",
                                         "precision":"Fraud precision", "recall":"Fraud recall",
                                         "f1":"Fraud F1"}), hide_index=True, width="stretch")
    st.markdown("### Influential vocabulary")
    if model is None:
        st.caption("Global coefficients are not part of the saved evaluation tables. The Job Screening page shows "
                   "true per-ad contributions when the trusted fitted model is available.")
        return
    try:
        terms = global_terms(model, n=7)
    except (AttributeError, KeyError, ValueError, TypeError):
        st.warning("The fitted model’s global vocabulary coefficients could not be verified.")
        return
    terms = sorted(terms, key=lambda pair: pair[1])
    if not terms:
        st.info("No non-zero global coefficients are available.")
        return
    weights = go.Figure(go.Bar(
        x=[w for _, w in terms], y=[name for name, _ in terms], orientation="h",
        marker_color=[FRAUD if w > 0 else LEGIT for _, w in terms],
        hovertemplate="%{y}<br>Signed coefficient: %{x:+.4f}<extra></extra>"))
    weights.update_xaxes(title="Linear SVM coefficient (not a probability)", zeroline=True, zerolinecolor=NAVY)
    _plot(st, _chart(weights, "Strongest positive and negative vocabulary weights", 520), "js-model-weights")
    st.caption("Positive weights push toward a flag and negative weights push away. For one advertisement, "
               "a phrase contributes its coefficient multiplied by that advertisement’s TF-IDF weight. "
               "A high coefficient is neither causal evidence nor proof of fraud.")


def _errors(st, go, data):
    st.markdown("### Error review")
    all_errors = data["errors"].sort_values("job_id")
    choices = ["All errors", "Missed fraud", "False alert"]
    select = st.segmented_control("Show", choices, default=choices[0], key="js-error-filter")
    errors = all_errors.loc[all_errors["error"].eq(select)] if select in choices[1:] else all_errors
    counts = all_errors["error"].value_counts()
    st.caption(f"{int(counts.get('Missed fraud', 0)):,} missed frauds and "
               f"{int(counts.get('False alert', 0)):,} false alerts in the saved holdout. "
               "The table intentionally omits advertisement text and personal details.")
    fig = go.Figure()
    for label, color in [("Missed fraud", FRAUD), ("False alert", LEGIT)]:
        part = errors.loc[errors["error"].eq(label)]
        fig.add_scatter(x=part["score"], y=[label] * len(part), customdata=part["job_id"],
                        mode="markers", marker={"color": color, "size": 9, "opacity": 0.75},
                        name=label, hovertemplate="Job ID: %{customdata}<br>Decision score: %{x:+.3f}<extra></extra>")
    fig.add_vline(x=0, line_color=NAVY, line_dash="dash")
    fig.update_xaxes(title="Raw SVM decision score (not a probability)")
    fig.update_layout(showlegend=False)
    _plot(st, _chart(fig, "Recorded decision scores for misclassifications", 260), "js-error-scores")
    table = errors.copy()
    for col in ("actual","prediction"):
        table[col] = table[col].map({0: "Legitimate", 1: "Fraudulent"})
    st.dataframe(table[["job_id", "error", "actual", "prediction","score"]].rename(columns={
        "job_id":"Dataset job ID", "error":"Error type", "actual":"Dataset label",
        "prediction":"Model prediction","score":"Raw decision score"}),
        column_config={"Raw decision score": st.column_config.NumberColumn(format="%.4f")},
        hide_index=True, width="stretch")
    st.caption("A false alert can unfairly discourage a legitimate application. A missed fraud may leave a "
               "dangerous ad unflagged. Verify independently whichever label appears.")


def render_analytics(model=None):
    """Render five independent analytics views over the immutable evidence."""
    import plotly.graph_objects as go
    import streamlit as st

    st.caption("EVIDENCE  /  JOBSHIELD")
    st.title("Analytics dashboard")
    st.write("Explore the saved evaluation and see where the classifier needs human review.")
    try:
        data = evidence()
    except (ValueError, OSError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"Verified evaluation could not be loaded. Restore the packaged artifacts before using this page. ({exc})")
        return
    held, dataset, selection, errors = st.tabs(
        ["Held-out results", "Dataset & split", "Model selection", "Error review"]
    )
    with held:
        _held_out(st, go, data)
    with dataset:
        _dataset(st, go, data)
    with selection:
        _validation(st, go, data, model)
    with errors:
        _errors(st, go, data)
    st.caption("Source: packaged dataset, saved split membership, fold results and held-out predictions. "
               "Metrics are recalculated and checked against the frozen run before display.")


TRAINING_FLOW = (
    ("Labeled data", "The EMSCAD dataset supplies five text fields and a binary fraud label."),
    ("Clean and group", "Fill missing text, decode HTML, remove tags, normalize and de-duplicate. "
                         "Identical cleaned descriptions are kept in one group."),
    ("Train and select", "Fit each TF-IDF vocabulary on the relevant training fold. Compare six settings "
                         "across three grouped validation folds by mean fraud F1."),
    ("Freeze and evaluate", "Refit the winning configuration on all training rows. Evaluate once on the held-out "
                            "group split and save the model, labels and raw decision scores."),
)
PREDICTION_FLOW = (
    ("Read the advertisement", "Use the five text inputs, or put a pasted advertisement into the description field."),
    ("Apply frozen preprocessing", "Normalize and concatenate text in field order, then apply the already fitted vocabulary."),
    ("Generate a screening result", "The frozen Linear SVM returns a class and raw decision score. Signed "
                                    "TF-IDF × coefficient contributions explain the score."),
    ("Support human review", "Show separately labeled heuristic warnings. Offer verification tips without "
                              "claiming to verify an employer or silently modifying the model result."),
)


def _architecture(st):
    def lane(name, flow, style):
        items = "".join(f"<li><strong>{html.escape(title)}</strong><p>{html.escape(copy)}</p></li>"
                        for title, copy in flow)
        return f'<section class="{style}" aria-label="{name}"><h4>{name}</h4><ol>{items}</ol></section>'
    st.html(
        """
        <style>
        .js-flow {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,16rem),1fr));gap:1rem;
                  margin:0.5rem 0 1rem;color:#14283F}
        .js-flow section {padding:1rem 1rem .5rem;background:#F0F7F6;border:1px solid #CADFD9;
                         border-radius:1rem;min-width:0}
        .js-flow section.js-predict {background:#F1F5F9;border-color:#D6E0EA}
        .js-flow h4 {font-size:1.05rem;color:#14283F;margin:0 0 .7rem;}
        .js-flow ol {list-style:none;counter-reset:steps;padding:0;margin:0}
        .js-flow li {counter-increment:steps;position:relative;padding:0 0 .9rem 2rem}
        .js-flow li::before {content:counter(steps);position:absolute;left:0;top:.1rem;
            color:white;background:#087C73;border-radius:50%;font-size:.75rem;
            width:1.3rem;height:1.3rem;line-height:1.3rem;text-align:center;z-index:1}
        .js-flow li:not(:last-child)::after {content:"";position:absolute;left:.61rem;top:1.3rem;
                    bottom:-.15rem;border-left:2px solid #8BB6AE}
        .js-flow p {margin:.2rem 0;font-size:.88rem;line-height:1.45;color:#34475B}
        </style><div class="js-flow">"""
        + lane("Training and evaluation · offline", TRAINING_FLOW, "js-train")
        + lane("Screening an ad · live", PREDICTION_FLOW, "js-predict")
        + "</div>"
    )


def render_insights():
    import streamlit as st

    st.caption("METHODOLOGY  /  JOBSHIELD")
    st.title("Model insights")
    st.write("Understand how text becomes a prediction, how the model was assessed, and where its conclusions stop.")
    st.markdown("### One project, two workflows")
    _architecture(st)
    st.caption("The fitted TF-IDF and Linear SVM connect the two flows. Live users do not train or tune the model.")
    task, features, candidates, evaluation, limitations = st.tabs(
        ["Task & data", "TF-IDF", "Model comparison", "Evaluation & explanations", "Limitations"]
    )
    with task:
        st.markdown("### A supervised binary classification task")
        st.write("The system learns text patterns from examples labeled legitimate (0) or fraudulent (1). "
                 "The five text inputs are title, company profile, description, requirements and benefits. "
                 "Structured dataset fields such as salary range, location and company-logo presence are not model inputs.")
        st.write(f"Dataset: [Employment Scam Aegean Dataset (EMSCAD), Kaggle mirror]({DATASET}). "
                 "The small fraud class makes accuracy a weak standalone measure. A classifier that rarely flags "
                 "anything can still look accurate.")
        st.markdown("### Clean the text without crossing the test boundary")
        st.write("Empty source fields become empty strings. Cleaning decodes HTML entities, removes tags, lowercases, "
                 "normalizes whitespace and joins the five fields in order. Identical combined texts are de-duplicated; "
                 "identical cleaned descriptions are kept together across train/holdout and within grouped validation.")
        st.write("De-duplication and grouping stop exact repeats from leaking across the split. They do not prove "
                 "that differently written near-duplicates or employer-level overlap are absent.")
    with features:
        st.markdown("### TF-IDF balances common and rare words")
        st.write("A unigram is one vocabulary token; a bigram is a pair of neighboring tokens. Frequency within an "
                 "advertisement is tempered, and words common across all training ads receive less weight. "
                 "The actual vectorizer uses unigrams and bigrams, sublinear TF, minimum document frequency 2, "
                 "and at most 50,000 features.")
        st.latex(r"\mathrm{tf}(t,d)=1+\log c_{t,d}\quad\text{when }c_{t,d}>0")
        st.latex(r"\mathrm{idf}(t)=\log\!\left(\frac{1+N}{1+\mathrm{df}(t)}\right)+1")
        st.latex(r"x_{t,d}=\mathrm{tf}(t,d)\,\mathrm{idf}(t)\quad\text{before row-wise }L_2\text{ normalization}")
        st.caption("An absent term has zero TF. The training fold supplies vocabulary and document frequencies.")
    with candidates:
        st.markdown("### Three model families, six settings")
        st.markdown(
            "- **Multinomial Naive Bayes** sums token evidence under a conditional independence assumption. "
            "The two tested smoothing strengths were α=0.01 and α=0.1.\n"
            "- **Logistic regression** learns a linear weighted combination of features. C controls regularization; "
            "the tested settings were C=1 and C=4.\n"
            "- **Linear SVM** learns a linear separating boundary with a margin. The tested settings were C=1 and C=4. "
            "Both Linear SVM and logistic regression used balanced class weights in this run."
        )
        st.write("Each setting was compared across three grouped folds of the training split. For a given fold, "
                 "only that fold’s training texts fit TF-IDF. The configuration with the highest mean fraud F1 "
                 "was refit on all training rows. The final holdout was not used for model or threshold selection.")
    with evaluation:
        st.markdown("### Read the metrics together")
        st.markdown(
            "- **Accuracy:** share of all ads that received the correct label.\n"
            "- **Fraud precision:** share of flagged ads labeled fraud (how often the alerts were right).\n"
            "- **Fraud recall:** share of labeled frauds flagged (how many frauds were caught).\n"
            "- **Fraud F1:** harmonic mean of fraud precision and recall.\n"
            "- **Average precision:** a summary of precision along the recall curve as score cutoffs vary."
        )
        st.write("A confusion matrix shows true negatives (legitimate, not flagged), false positives (false alerts), "
                 "false negatives (missed frauds) and true positives (fraud caught). Each error matters in a different way.")
        st.latex(r"s(d)=b+\sum_t x_{t,d}\,w_t")
        st.write("The intercept plus the token contributions reconstructs the decision score. A positive term lifts the "
                 "score toward a flag and a negative term lowers it. The score is not a calibrated fraud probability. "
                 "Separate rules may warn about language such as requests for payment even when the model does not flag it.")
    with limitations:
        st.markdown("### Review before acting")
        st.warning(DISCLAIMER)
        st.write("Performance describes the saved labeled holdout, not all job markets or all languages. "
                 "New scam patterns, domain shift, paraphrases and short or unfamiliar descriptions can reduce reliability. "
                 "Model terms are associations learned from historical labels, not evidence of motive or employer identity.")
        st.write("Possible next steps: test on independently collected recent advertisements, measure performance by language "
                 "and market, audit near-duplicates and employer overlap, and only evaluate calibration with separate data "
                 "if a calibrated probability is genuinely needed.")
        st.write("Verify the posting through the employer’s official careers page and an independently sourced contact. "
                 "Do not send money, bank information or identity documents based on a screening result.")


def render_about():
    import streamlit as st

    st.caption("ABOUT  /  JOBSHIELD")
    st.title("About JobShield")
    st.write("JobShield is a machine learning research prototype that uses advertisement text to support early fraud screening.")
    st.info(DISCLAIMER)
    left, right = st.columns(2)
    with left:
        st.markdown("### Research context")
        st.markdown("Local prototype for English-language recruitment-ad screening.")
    with right:
        st.markdown("### Collaboration")
        st.markdown("Collaborative project, with AI assistance in implementation and documentation.")
        st.caption("Research work; not an endorsement or employer-verification service.")
    st.markdown("### Objectives")
    st.markdown("- Screen job advertisement text for potential fraud.\n"
                "- Explain influential text features without treating scores as probabilities.\n"
                "- Compare candidate algorithms using grouped validation and show held-out errors honestly.")
    st.markdown("### Source and technologies")
    st.write(f"Dataset: [EMSCAD, Real / Fake Job Posting Prediction]({DATASET}). "
             "Libraries: Python, pandas, scikit-learn, Streamlit, Plotly and Jupyter. "
             "The fitted TF-IDF and Linear SVM are preserved from the verified run.")
    st.markdown("### Responsible use")
    st.write("Use public ad text or fictional examples. Remove private contact details and personal information before entering "
             "an advertisement. Screening history is limited to the active Streamlit session; downloadable files are created only "
             "when you choose to save them. Keep exported files private if they contain information you entered.")
    st.markdown("### Limitations and future work")
    st.write("The system does not establish whether an employer, website, or vacancy is real. "
             "Better coverage would require recent independently verified data, wider language testing and "
             "separate evaluation of new thresholds or probability calibration.")
