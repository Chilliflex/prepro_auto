"""
Generates the PrePro Auto TECHNICAL guide PDF:
  A. Every stats/ML/DL model used, why it beats the alternatives, with examples
  B. Folder + file guide (what each does, key functions, why)
  C. Training-readiness + pipeline reuse (honest caveats)
  D. Security & privacy (local-first, what the AI sees, does it train on your data)
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable,
)
from reportlab.lib.colors import HexColor

C_ORANGE = HexColor("#E8611A"); C_DARK = HexColor("#1A1A2E"); C_MID = HexColor("#2D2D44")
C_ACCENT = HexColor("#16213E"); C_GREEN = HexColor("#27AE60"); C_BLUE = HexColor("#2980B9")
C_RED = HexColor("#C0392B"); C_GRAY = HexColor("#7F8C8D"); C_LGRAY = HexColor("#ECF0F1")
C_ROW = HexColor("#F8F4F0"); C_WHITE = colors.white
PAGE_W, PAGE_H = A4
MARGIN = 1.7 * cm
CW = PAGE_W - 2 * MARGIN

S = getSampleStyleSheet()
def add(name, **kw):
    st = ParagraphStyle(name=name, **kw)
    if name in S.byName: S.byName[name] = st
    else: S.add(st)

add("CoverT", fontName="Helvetica-Bold", fontSize=34, textColor=C_WHITE, leading=40, alignment=TA_CENTER)
add("CoverS", fontName="Helvetica", fontSize=14, textColor=HexColor("#FFD1A8"), leading=19, alignment=TA_CENTER)
add("CoverM", fontName="Helvetica", fontSize=10.5, textColor=HexColor("#CCCCCC"), leading=15, alignment=TA_CENTER)
add("Banner", fontName="Helvetica-Bold", fontSize=20, textColor=C_WHITE, leading=25, alignment=TA_CENTER)
add("BannerS", fontName="Helvetica", fontSize=11.5, textColor=HexColor("#FFD1A8"), leading=15, alignment=TA_CENTER)
add("H1", fontName="Helvetica-Bold", fontSize=16, textColor=C_DARK, leading=21, spaceBefore=16, spaceAfter=5)
add("H2", fontName="Helvetica-Bold", fontSize=12.5, textColor=C_ORANGE, leading=17, spaceBefore=12, spaceAfter=3)
add("H3", fontName="Helvetica-Bold", fontSize=10.5, textColor=C_ACCENT, leading=14, spaceBefore=8, spaceAfter=2)
add("Body", fontName="Helvetica", fontSize=9.7, textColor=C_DARK, leading=14, spaceAfter=4, alignment=TA_JUSTIFY)
add("Small", fontName="Helvetica", fontSize=8.8, textColor=C_DARK, leading=12.5, spaceAfter=2, alignment=TA_JUSTIFY)
add("Cap", fontName="Helvetica-Oblique", fontSize=8.3, textColor=C_GRAY, leading=11, alignment=TA_CENTER, spaceAfter=6)
add("TOC", fontName="Helvetica", fontSize=10.3, textColor=C_DARK, leading=17, leftIndent=6)
add("Callout", fontName="Helvetica", fontSize=9.3, textColor=HexColor("#154360"), leading=13.5,
    leftIndent=8, rightIndent=8, backColor=HexColor("#D6EAF8"), borderPad=7, spaceBefore=4, spaceAfter=4)
add("Warn", fontName="Helvetica", fontSize=9.3, textColor=HexColor("#6E2F0A"), leading=13.5,
    leftIndent=8, rightIndent=8, backColor=HexColor("#FDEBD0"), borderPad=7, spaceBefore=4, spaceAfter=4)
add("Good", fontName="Helvetica", fontSize=9.3, textColor=HexColor("#145A32"), leading=13.5,
    leftIndent=8, rightIndent=8, backColor=HexColor("#D5F5E3"), borderPad=7, spaceBefore=4, spaceAfter=4)

def P(t, s="Body"): return Paragraph(t, S[s])
def sp(h=0.25): return Spacer(1, h*cm)
def hr(c=C_ORANGE, w=1.4): return HRFlowable(width="100%", thickness=w, color=c, spaceAfter=6)

def banner(title, sub=""):
    rows = [[Paragraph(title, S["Banner"])]]
    if sub: rows.append([Paragraph(sub, S["BannerS"])])
    t = Table(rows, colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),C_DARK),("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("TOPPADDING",(0,0),(-1,-1),12),("BOTTOMPADDING",(0,0),(-1,-1),12),("ROUNDEDCORNERS",[6])]))
    return t

def table(headers, rows, widths=None, fs=8.8):
    widths = widths or [CW/len(headers)]*len(headers)
    hp = ParagraphStyle("hp", fontName="Helvetica-Bold", fontSize=fs, textColor=C_WHITE, leading=fs+3)
    cp = ParagraphStyle("cp", fontName="Helvetica", fontSize=fs, textColor=C_DARK, leading=fs+3.2)
    data = [[Paragraph(h, hp) for h in headers]]
    for r in rows: data.append([Paragraph(str(c), cp) for c in r])
    style = [("BACKGROUND",(0,0),(-1,0),C_MID),("GRID",(0,0),(-1,-1),0.35,HexColor("#CCCCCC")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5)]
    for i in range(1,len(data)):
        if i % 2 == 0: style.append(("BACKGROUND",(0,i),(-1,i),C_ROW))
    t = Table(data, colWidths=widths); t.setStyle(TableStyle(style)); return t

def code(text):
    rows = [[Paragraph(l.replace(" ","&nbsp;").replace("<","&lt;").replace(">","&gt;"),
        ParagraphStyle("c", fontName="Courier", fontSize=8.3, textColor=HexColor("#1E3A5F"), leading=11.5))]
        for l in text.strip("\n").split("\n")]
    t = Table(rows, colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),HexColor("#EEF4FB")),("BOX",(0,0),(-1,-1),0.7,C_BLUE),
        ("LEFTPADDING",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),2),("BOTTOMPADDING",(0,0),(-1,-1),2),
        ("ROUNDEDCORNERS",[3])])); return t

def model_card(name, kind, what, why, example):
    """A model entry: title bar + What / Why best / Example."""
    kc = {"Statistics": C_BLUE, "ML": C_GREEN, "ML (unsupervised)": C_GREEN,
          "Heuristic": C_GRAY, "Rules": C_GRAY}.get(kind, C_ACCENT)
    hdr = Table([[Paragraph(f"<b>{name}</b>", ParagraphStyle("mh", fontName="Helvetica-Bold",
        fontSize=10.5, textColor=C_WHITE, leading=14)),
        Paragraph(kind, ParagraphStyle("mk", fontName="Helvetica-Bold", fontSize=8,
        textColor=C_WHITE, leading=11, alignment=TA_CENTER))]],
        colWidths=[CW-2.6*cm, 2.6*cm])
    hdr.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),C_MID),("BACKGROUND",(1,0),(1,-1),kc),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LEFTPADDING",(0,0),(-1,-1),9),("ROUNDEDCORNERS",[3])]))
    body = Table([
        [Paragraph(f"<b>What:</b> {what}", S["Small"])],
        [Paragraph(f"<b>Why it's the best fit (vs alternatives):</b> {why}", S["Small"])],
        [Paragraph(f"<b>Example:</b> {example}", S["Small"])],
    ], colWidths=[CW])
    body.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),HexColor("#FAFAFA")),("BOX",(0,0),(-1,-1),0.4,HexColor("#DDD")),
        ("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LINEBELOW",(0,0),(-1,-2),0.3,HexColor("#EEE"))]))
    return [hdr, body, sp(0.18)]

def on_page(c, doc):
    c.saveState()
    c.setFillColor(C_DARK); c.rect(0,0,PAGE_W,1*cm,fill=1,stroke=0)
    c.setFont("Helvetica",7.3); c.setFillColor(C_WHITE)
    c.drawString(MARGIN,0.35*cm,"PrePro Auto - Technical & Developer Guide - MIT License")
    c.drawRightString(PAGE_W-MARGIN,0.35*cm,f"Page {doc.page}")
    c.setStrokeColor(C_ORANGE); c.setLineWidth(2); c.line(MARGIN,PAGE_H-0.55*cm,PAGE_W-MARGIN,PAGE_H-0.55*cm)
    c.restoreState()

story = []

# ── COVER ──
cover = Table([[Paragraph("PrePro Auto", S["CoverT"])],
    [Paragraph("Technical &amp; Developer Guide", S["CoverS"])],
    [Paragraph("Models &middot; Codebase &middot; Pipeline &middot; Security", S["CoverM"])]],
    colWidths=[CW])
cover.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),C_DARK),("ALIGN",(0,0),(-1,-1),"CENTER"),
    ("TOPPADDING",(0,0),(-1,-1),26),("BOTTOMPADDING",(0,0),(-1,-1),26),("ROUNDEDCORNERS",[10])]))
story += [sp(2.2), cover, sp(0.8)]
story.append(P("This guide documents <b>every statistical, machine-learning, and (intentionally avoided) "
    "deep-learning</b> method PrePro Auto uses and why each beats its alternatives; a "
    "<b>file-by-file map</b> of the codebase; a clear answer on whether the cleaned data is "
    "<b>training-ready and the pipeline reusable</b>; and a frank <b>security &amp; privacy</b> "
    "assessment of what happens to your data and whether any AI is trained on it.", "Body"))
story.append(sp(0.3))
story.append(Paragraph("v1.0.0 beta &middot; Author: Shivanshu Pandey &middot; github.com/Chilliflex/prepro_auto",
    S["Cap"]))
story.append(PageBreak())

# ── TOC ──
story.append(P("Contents", "H1")); story.append(hr())
for t in ["A.  Statistics / ML / DL models — what, why best, examples",
          "B.  Codebase guide — every folder &amp; file",
          "C.  Is the data training-ready? Is the pipeline reusable?",
          "D.  Security &amp; privacy — is it safe? Does any AI train on your data?"]:
    story.append(P(f"<font color='#E8611A'><b>&#9632;</b></font>&nbsp;&nbsp;{t}", "TOC"))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════════════
# SECTION A — MODELS
# ══════════════════════════════════════════════════════════════════════════
story.append(banner("SECTION A", "Statistics / ML / DL models — and why each wins")); story.append(sp(0.4))
story.append(P("Guiding principle: <b>use the simplest method that is provably correct.</b> Where the right "
    "answer is mathematically derivable from a column's distribution, PrePro Auto uses a statistical "
    "test — not a model. ML is used only where the data itself must inform the choice. <b>No deep "
    "learning is used</b>, and the reasons are given at the end of this section.", "Body"))

story.append(P("A.1  Type &amp; semantic understanding", "H2")); story.append(hr())
for c in model_card("Regex + match-rate type inference", "Statistics",
    "Classifies each column into 16 semantic types (numeric_continuous/discrete, categorical, datetime, "
    "identifier, boolean, currency, percentage, free_text, …) by sampling values and measuring how well "
    "they match typed patterns.",
    "A pattern match-rate is transparent and deterministic — you can see exactly why a column was typed a "
    "certain way. A trained classifier would be opaque, need labelled data, and overfit to one domain.",
    "A column of '2BHK', '3 BHK' matches the categorical/text pattern, not numeric — so it is flagged for "
    "the 'extract number' transform instead of being silently coerced."): story.append(c)
for c in model_card("Dictionary + name heuristics + optional LLM (semantics)", "Heuristic",
    "Corrects statistical misfires using the column NAME (e.g. 'Votes' looks unique like an ID, but the "
    "name means a measurement) and detects ordinal order (Poor &lt; Average &lt; Good).",
    "Three cheap offline layers (dictionary &rarr; name keywords &rarr; rules) solve ~90% of cases instantly; "
    "the LLM is only a 4th, optional tie-breaker. Cheaper, faster, and private versus calling a model for "
    "every column.",
    "'Rating text' with values Poor/Average/Good/Excellent is detected as ORDINAL, so encoding preserves "
    "the ranking instead of scrambling it with one-hot."): story.append(c)

story.append(P("A.2  Missing values — mechanism &amp; imputation", "H2")); story.append(hr())
for c in model_card("MCAR / MAR / MNAR mechanism detection", "Statistics",
    "For each column with gaps, tests whether 'is-missing' correlates with other columns (&rarr; MAR), or the "
    "observed values are heavily skewed (&rarr; MNAR), else MCAR.",
    "A lightweight, explainable proxy for Little's MCAR test — no extra dependency, and every verdict comes "
    "with a reason. Picking an imputer without knowing the mechanism is the classic way to bias a model.",
    "If missingness in 'income' correlates with 'job_type', it is MAR &rarr; MICE is recommended over a flat "
    "median, because the median would erase that relationship."): story.append(c)
for c in model_card("Median / Mode fill", "Statistics",
    "Fills numeric gaps with the median, categorical gaps with the mode.",
    "Zero-model, robust to outliers (median &gt; mean), and maximally interpretable. Best when little is "
    "missing or the column is well-behaved — adding KNN/MICE there is wasted compute.",
    "A 2%-missing 'age' column at MCAR: median fill is faster and just as accurate as KNN."): story.append(c)
for c in model_card("KNN imputation (sklearn KNNImputer, k=5)", "ML",
    "Fills a gap from the k most similar complete rows.",
    "Uses inter-column relationships (unlike median) without the cost of full regression (unlike MICE). The "
    "sweet spot at LOW missing rates.",
    "A few missing 'total_sqft' values are inferred from rooms+bath+price of nearby similar houses."): story.append(c)
for c in model_card("MICE — IterativeImputer (regression chains)", "ML",
    "Models each incomplete column as a regression on all others, iterating to convergence.",
    "The gold standard for MAR data with moderate missingness; captures multivariate structure a single "
    "imputer cannot. Reserved for when simpler fills are demonstrably insufficient (it is the heaviest).",
    "20% missing across several correlated financial columns &rarr; MICE reconstructs them coherently."): story.append(c)
for c in model_card("Indicator + fill (was-missing flag)", "Statistics",
    "Adds a 0/1 '&lt;col&gt;__was_missing' column, then fills.",
    "When missingness is itself informative (MNAR), this preserves that signal; silently imputing would "
    "delete a real predictor.",
    "'income' missing because high earners decline to answer &rarr; the flag keeps that predictive signal."): story.append(c)

story.append(P("A.3  Outliers", "H2")); story.append(hr())
for c in model_card("IQR / Tukey fence (k=1.5 and k=3.0)", "Statistics",
    "Flags values below Q1&minus;k&middot;IQR or above Q3+k&middot;IQR; k=3 marks 'far-out' extremes.",
    "Distribution-free and universally understood; no normality assumption (unlike a plain z-score). Two "
    "fences separate 'mild' from 'likely data-error' extremes.",
    "A house priced at 90,000 (lakhs) sits far beyond the upper fence &rarr; flagged as a likely typo."): story.append(c)
for c in model_card("Modified z-score / Hampel (median + MAD, thr 3.5)", "Statistics",
    "0.6745&middot;(x&minus;median)/MAD — a robust z-score.",
    "Uses median+MAD, so existing outliers don't inflate the scale and mask each other (the fatal flaw of "
    "mean+std z-scores). Run alongside IQR: a value is flagged if either catches it.",
    "In a column with several extreme values, MAD still detects each one; a classic z-score would hide them."): story.append(c)
for c in model_card("Isolation Forest (n=200, contamination=auto)", "ML (unsupervised)",
    "Detects whole ROWS that are anomalous in combination across numeric columns.",
    "The only method here that finds MULTIVARIATE outliers — rows where every single value looks normal but "
    "the combination is impossible. Tree-based, scales near-linearly, needs no labels or distance metric "
    "tuning (vs LOF/one-class SVM).",
    "age=25 with experience=40 years: each value is plausible alone; the row is flagged as a data error."): story.append(c)

story.append(P("A.4  Scaling / normalization", "H2")); story.append(hr())
for c in model_card("Shapiro-Wilk (n&lt;5000) / Kolmogorov-Smirnov (n&ge;5000)", "Statistics",
    "Normality gate: decides whether a column is Gaussian, which dictates the scaler.",
    "Shapiro-Wilk is the most powerful normality test on small samples; it becomes unreliable past ~5000, "
    "where KS against a fitted normal is used instead. Choosing the scaler from a TEST (not a guess) is what "
    "makes the result defensible.",
    "A bell-shaped 'height' passes Shapiro &rarr; StandardScaler; a skewed 'price' fails &rarr; a power transform."): story.append(c)
for c in model_card("Standard / Robust / MinMax / Box-Cox / Yeo-Johnson / log1p", "Statistics",
    "The scaler is selected deterministically from the column's shape: Gaussian&rarr;Standard, "
    "heavy-tailed&rarr;Robust, bounded&rarr;MinMax, skewed-positive&rarr;Box-Cox, skewed-any-sign&rarr;"
    "Yeo-Johnson, zero-inflated counts&rarr;log1p.",
    "Each is optimal for a specific distribution; applying StandardScaler to skewed data (a common mistake) "
    "leaves long tails that hurt distance- and gradient-based models. The decision tree removes the guesswork.",
    "Right-skewed 'price' (all &gt; 0) &rarr; Box-Cox pulls it toward normal; income with zeros &rarr; Yeo-Johnson."): story.append(c)

story.append(P("A.5  Correlation, leakage &amp; encoding", "H2")); story.append(hr())
for c in model_card("Pearson / Spearman correlation (|r| &ge; 0.85)", "Statistics",
    "Finds redundant numeric pairs; Spearman fallback for skewed columns.",
    "Pearson captures linear redundancy; Spearman captures monotonic redundancy when data is skewed. "
    "Dropping one of a near-duplicate pair stabilises linear models and trees alike.",
    "'sqft' and 'sqm' correlate at 0.99 &rarr; keep one; the other adds no information."): story.append(c)
for c in model_card("Leakage detection (ID uniqueness, target-leak |r|&ge;0.95)", "Heuristic",
    "Flags near-unique ID-like columns, constants, and features almost perfectly correlated with the target "
    "(or whose name contains the target).",
    "Leakage is the #1 cause of 'great in training, broken in production'. A simple uniqueness/correlation "
    "rule catches the common cases cheaply and explainably.",
    "A 'final_price_with_tax' column leaks the target 'price' &rarr; flagged for removal before training."): story.append(c)
for c in model_card("Encoding routed by cardinality (label / ordinal / one-hot / frequency / target)", "ML",
    "Boolean&rarr;label(0/1); known order&rarr;ordinal; &le;~10 categories&rarr;one-hot; many&rarr;frequency; "
    "with a target&rarr;target (mean) encoding.",
    "Each encoder fits a different cardinality: one-hot on a high-cardinality column explodes dimensionality; "
    "label encoding invents a fake order. Routing by cardinality avoids both failure modes automatically.",
    "'location' with 81 values &rarr; frequency encoding (one compact numeric column) instead of 81 one-hot "
    "columns; 'area_type' with 4 values &rarr; one-hot."): story.append(c)

story.append(P("A.6  Drift &amp; data quality", "H2")); story.append(hr())
for c in model_card("Population Stability Index (PSI) + KS two-sample", "Statistics",
    "Compares a reference dataset to a new one per column; PSI bands: &lt;0.10 stable, 0.10-0.25 moderate, "
    "&ge;0.25 significant. KS tests numeric distribution shift.",
    "PSI is the banking/credit-risk industry standard for monitoring; KS adds a distribution-level test. "
    "Together they catch silent input drift that quietly degrades a deployed model — without any model.",
    "This month's 'income' distribution shifts (PSI 0.31) vs training &rarr; verdict: retrain / re-validate."): story.append(c)
for c in model_card("0-100 quality score", "Rules",
    "A weighted blend of completeness, type consistency, duplicate rate, and outlier rate.",
    "A single, glanceable headline so non-experts can see 'before 61 &rarr; after 98' improvement. Rule-based "
    "so it is stable and explainable, not a black-box number.",
    "Bengaluru house data scored 61.2 raw &rarr; 93.4 after the guided clean."): story.append(c)

story.append(sp(0.2))
story.append(P("Why NO deep learning?", "H3"))
story.append(P("DL would be the wrong tool here, not a missing feature: (1) tabular preprocessing decisions "
    "are <b>derivable from statistics</b> — a neural net to pick 'StandardScaler for a Gaussian column' adds "
    "opacity, not accuracy; (2) DL needs <b>large labelled training data</b> that a per-dataset cleaning task "
    "doesn't have; (3) it would make every decision <b>unexplainable</b>, killing the human-in-the-loop value; "
    "(4) it would be <b>slow and heavy</b> for zero benefit. Field-standard stats + targeted ML give better, "
    "faster, auditable results.", "Good"))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════════════
# SECTION B — CODEBASE
# ══════════════════════════════════════════════════════════════════════════
story.append(banner("SECTION B", "Codebase guide — every folder &amp; file")); story.append(sp(0.4))
story.append(P("PrePro Auto is a FastAPI backend + a shared preprocessing engine + a local web UI + a "
    "notebook bridge. One engine drives all three interfaces, so results are identical everywhere. Below is "
    "every folder and file, what it does, and its key functions.", "Body"))

def folder(title, intro, rows):
    story.append(P(title, "H2"))
    if intro: story.append(P(intro, "Small"))
    story.append(table(["File", "What it does &amp; key functions"], rows, widths=[5.2*cm, CW-5.2*cm]))
    story.append(sp(0.15))

folder("prepro_auto/  — the public pip package",
    "The thin, importable layer users actually call. Re-exports the engine so the published code is identical to the tested source.",
    [["__init__.py", "Public API: <b>launch(df)</b>, <b>launch_file(path)</b>, "
      "<b>Session</b>, <b>set_api_key(provider, key)</b>. Each defers to app.notebook."],
     ["cli.py", "Console entry point <b>prepro_auto</b> &rarr; starts the uvicorn web workbench (main()), with --host/--port/--reload."]])

folder("app/  — application root",
    "",
    [["main.py", "Builds the FastAPI app, includes the API router, serves the workbench/review HTML and static assets, sets CORS for localhost."],
     ["__init__.py", "Marks the package."]])

folder("app/core/  — configuration &amp; infrastructure", "",
    [["config.py", "Pydantic <b>Settings</b> (env/.env): DB URL, storage backend, upload limits, LLM provider+keys. <b>effective_max_upload_mb</b> is RAM-aware."],
     ["memory.py", "<b>estimate_limits()</b> / <b>fits_heavy_ops()</b> — honest, machine-specific upload ceilings (streamable vs heavy KNN/MICE)."],
     ["logging.py", "<b>get_logger()</b> — consistent structured logging."]])

folder("app/db/  — persistence", "",
    [["session.py", "SQLAlchemy engine + session factory. <b>init_db()</b> creates tables; <b>get_db()</b> yields a session (SQLite by default, Postgres in hosting mode)."]])

folder("app/models/  — database tables (ORM)", "",
    [["job.py", "<b>PipelineJob</b> — one uploaded/registered dataset (id, filename, storage key, status, profile_json, quality_score, shape)."],
     ["snapshot.py", "<b>PipelineSnapshot</b> (every versioned dataset state) and <b>TransformationLog</b> (the audit trail: one row per applied action)."],
     ["decision.py", "<b>DecisionCard</b> — the HITL unit: finding, recommendation, confidence, alternatives (JSON), params, status, human_decision."]])

folder("app/preprocessing/  — THE ENGINE (pure functions, no I/O)",
    "Field-standard statistics + ML. These modules are the brains; they take a DataFrame and return findings/recommendations.",
    [["type_inference.py", "<b>infer_column_type()</b> — 16 semantic types via regex match-rates."],
     ["semantics.py / abbreviations.py", "Name expansion, ID-vs-measurement correction, ordinal detection (dictionary + heuristics + optional LLM)."],
     ["profiler.py", "<b>profile_dataframe()</b>, <b>profile_column()</b>, <b>compute_quality_score()</b> — per-column stats + 0-100 score."],
     ["missing_values.py", "<b>detect_mechanism()</b> (MCAR/MAR/MNAR) + <b>recommend_strategy()</b>."],
     ["imputation.py", "<b>apply_action()</b> — executes median/mode/KNN/MICE/indicator+fill, cap/drop outliers, scaling, encoding."],
     ["outliers.py", "<b>detect_univariate()</b> (IQR+Hampel), <b>detect_multivariate()</b> (Isolation Forest)."],
     ["scaling.py", "<b>select_scaler()</b> + normality tests (Shapiro/KS) &rarr; the right scaler."],
     ["correlation.py", "<b>find_correlated_pairs()</b>, <b>detect_leakage()</b>."],
     ["encoding.py", "<b>recommend_encoding()</b> — cardinality-routed encoder choice."],
     ["transforms.py", "18 safe preset ops + the <b>sandboxed expression</b> evaluator + <b>group_aggregate</b>."]])

folder("app/services/  — orchestration (engine + DB + storage)",
    "Each stage service clears old cards, runs the engine, builds DecisionCards, auto-approves high-confidence ones.",
    [["profiling_service.py", "<b>run_profiling_sync()</b> — profile a job, store profile_json."],
     ["missing_value_service / outlier_service / scaling_service / encoding_service", "Run each clean stage &rarr; DecisionCards."],
     ["decision_alternatives.py", "Builds <b>contextual</b> per-column options with confidence + a one-line 'why'."],
     ["execution_service.py", "<b>execute_stage()</b> — applies resolved decisions, writes a new snapshot + audit logs."],
     ["versioning_service.py", "<b>load_active_dataframe()</b>, <b>commit_dataframe()</b>, <b>undo()/redo()/history()</b> (version tree)."],
     ["transform_service.py", "<b>run_transform()</b> / <b>run_batch()</b> — preset/expression transforms as undoable versions."],
     ["visualization_service.py / dashboard_service.py", "Chart data, condition metrics, before/after KPI dashboard."],
     ["drift_service.py", "<b>detect_drift()</b> — PSI + KS per column."],
     ["export_service.py", "<b>export_clean_data()</b> (CSV/Parquet), <b>export_audit_pdf()</b>, <b>export_pipeline_code()</b>."],
     ["file_reader.py", "<b>read_dataframe()</b> — robust CSV/Excel/JSON/Parquet with encoding+delimiter auto-detect."],
     ["storage.py", "<b>LocalStorage</b> (default) / S3 backend — save/load raw uploads &amp; snapshots."],
     ["dataset_inspector.py", "<b>inspect_dataframe()</b> — JSON-safe preview for the UI."],
     ["llm_client.py", "Optional 5-provider LLM wrapper; disabled unless a key is set."],
     ["llm_transform_service.py", "Turns plain-English requests into VALIDATED safe-op plans (never raw code)."]])

folder("app/api/  — HTTP routes", "",
    [["router.py", "Aggregates all route modules under /api/v1."],
     ["routes/datasets.py", "Upload, profile, preview, <b>view</b>, history, <b>undo/redo</b>, system limits/LLM config."],
     ["routes/decisions.py", "Run each stage; list cards; <b>approve / override / skip / drop-column</b>."],
     ["routes/execution.py", "<b>Execute stage</b> &rarr; new snapshot."],
     ["routes/transform.py", "Preset/expression/batch transforms, charts, metrics, <b>dashboard</b>, <b>drift</b>, AI assist."],
     ["routes/export.py", "Download clean data / audit PDF / pipeline.py."],
     ["routes/health.py", "Liveness check."]])

folder("app/schemas/  — API contracts", "",
    [["job.py / decision.py / execution.py", "Pydantic request/response models (validation + docs)."]])

folder("app/web/  — the local workbench UI", "",
    [["workbench.html", "The 6-step single-page workbench (upload &rarr; profile &rarr; view &rarr; clean &rarr; transform &rarr; export), AI panel, dashboard, drift."],
     ["review.html", "A focused decision-review page."]])

folder("app/workers/  — background jobs (hosting mode only)", "",
    [["celery_app.py / tasks.py", "Celery app + tasks (e.g. async profiling) for a hosted, multi-user deployment. Not needed for local use."]])

folder("Supporting files (repo root)", "",
    [["pyproject.toml", "Package metadata, dependencies, the <b>prepro_auto</b> console script, extras ([ai], [hosting], [dev])."],
     ["tests/", "223 pytest tests covering the engine, services, transforms and decision alternatives end-to-end."],
     [".github/workflows/test.yml", "CI: runs the suite on Python 3.10/3.11/3.12 on every push."],
     ["docs/", "Screenshots, this guide, and the complete user guide PDF."]])
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════════════
# SECTION C — TRAINING READY + PIPELINE REUSE
# ══════════════════════════════════════════════════════════════════════════
story.append(banner("SECTION C", "Training-ready data &amp; pipeline reuse")); story.append(sp(0.4))

story.append(P("C.1  Is the cleaned dataset ready to pass straight into an ML/DL pipeline?", "H2")); story.append(hr())
story.append(P("<b>Yes — for most models, directly.</b> After the clean stages run, the output frame is: "
    "numeric (categoricals encoded), free of missing values (imputed, if you applied the missing stage), "
    "outlier-treated, scaled, and stripped of leaking/redundant columns. In a notebook:", "Body"))
story.append(code(
    "session = prepro_auto.launch_file(\"data.csv\")\n"
    "# Review and execute chosen Clean stages in the workbench.\n"
    "df = session.current()\n"
    "X = df.drop(columns=[\"price\"]);  y = df[\"price\"]\n"
    "model.fit(X, y)            # scikit-learn / XGBoost / LightGBM / PyTorch / TF"))
story.append(P("Sensible caveats (true of any preprocessing tool): keep the <b>target</b> out of scaling/"
    "encoding as a feature (skip those decisions for the target); for a pure "
    "deep-learning model you may still want task-specific steps (embeddings for very high-cardinality IDs, "
    "sequence shaping for time series) that are outside tabular preprocessing.", "Small"))
story.append(P("<b>Quick checklist the cleaned frame satisfies:</b>", "H3"))
story.append(table(["Requirement for model.fit()", "Handled by"],
    [["No missing values", "Missing-values stage (median/mode/KNN/MICE/indicator)"],
     ["All-numeric features", "Encoding stage (label/ordinal/one-hot/frequency/target)"],
     ["Comparable feature scales", "Scaling stage (Standard/Robust/MinMax/power/log1p)"],
     ["No leakage / no constant / no near-duplicate columns", "Correlation &amp; leakage stage"],
     ["Outliers handled", "Outlier stage (cap to fence / drop rows)"]],
    widths=[8*cm, CW-8*cm]))

story.append(P("C.2  Will the exported pipeline.py be useful for FUTURE datasets with the same columns?", "H2")); story.append(hr())
story.append(P("<b>Yes — that is exactly its purpose, with one important nuance to understand.</b> The Export "
    "step generates a standalone <font name='Courier'>pipeline.py</font> (pandas + scikit-learn, no PrePro "
    "Auto dependency) that replays the exact <i>sequence</i> of decisions you approved:", "Body"))
story.append(code("python data_pipeline.py  new_raw.csv  ready.csv"))
story.append(P("For a refreshed extract with the <b>same schema</b> (next month's data, the same columns), it "
    "re-applies: the same columns dropped, the same encoder per column, the same scaler per column, the same "
    "imputation strategy, the same outlier caps — giving you a consistent, reproducible clean every run. "
    "Drop it into Airflow / Prefect / a CI job.", "Body"))
story.append(P("<b>The nuance (be aware for production train/serve):</b> the generated script <b>re-fits</b> "
    "statistics on whatever data you feed it — it recomputes each column's median, scaler parameters, "
    "frequency map, and one-hot categories from the NEW file rather than freezing the values learned on your "
    "original data. For periodic batch re-cleaning of the same kind of data, that is exactly what you want. "
    "For strict train/serve consistency (where inference must use the TRAINING-set statistics), you should "
    "freeze the fitted transformers — e.g. save them with joblib and load at serve time — instead of "
    "re-fitting. One step, <font name='Courier'>drop_outlier_rows</font>, uses fixed row indices from the "
    "original run and is therefore skipped/limited on new rows by design.", "Warn"))
story.append(P("<b>Rule of thumb:</b> pipeline.py is ideal as a <i>reproducible cleaning recipe</i> for the "
    "same data shape. If you need frozen, leak-free train/serve parameters, treat it as the starting point "
    "and persist the fitted transformers.", "Callout"))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════════════
# SECTION D — SECURITY
# ══════════════════════════════════════════════════════════════════════════
story.append(banner("SECTION D", "Security &amp; privacy — is it safe? Does AI train on your data?")); story.append(sp(0.4))

story.append(P("D.1  Where your data lives", "H2")); story.append(hr())
story.append(P("PrePro Auto is <b>local-first</b>. When you <font name='Courier'>pip install</font> and run it, "
    "the server, the database, and the file storage all run on <b>your machine</b>:", "Body"))
story.append(table(["Concern", "Reality"],
    [["Where is the dataset stored?", "On your disk only — raw upload in <font name='Courier'>./storage/</font>, versions as local Parquet snapshots."],
     ["Where is metadata stored?", "A local SQLite file (<font name='Courier'>prepro_auto.db</font>) by default. No external DB."],
     ["Does it phone home / send telemetry?", "No. There is no analytics, tracking, or usage reporting anywhere in the code."],
     ["Does the browser upload to a server?", "The 'server' is localhost on your own machine. With the notebook bridge, the DataFrame never leaves the process."]],
    widths=[6*cm, CW-6*cm]))
story.append(P("Because everything is local and MIT-licensed, you can read every line and run it fully "
    "air-gapped (no internet) — the entire engine works offline.", "Good"))

story.append(P("D.2  &ldquo;The AI scans my dataset&rdquo; — what the AI actually sees", "H2")); story.append(hr())
story.append(P("AI is <b>optional and off by default.</b> Nothing is sent anywhere unless <b>you</b> enable a "
    "provider and paste your own API key. When enabled, the AI is used only for column-semantics hints and "
    "the plain-English assistant — and it is sent a tiny <b>schema sample</b>, never the full dataset:", "Body"))
story.append(table(["What is sent to the AI (only when you enable it)", "What is NOT sent"],
    [["Column names &amp; dtypes", "The full dataset / all rows"],
     ["A few sample values per column (default &le; 8 distinct)", "Raw files"],
     ["Row/column counts and basic stats", "Anything when AI is disabled (the default)"],
     ["For previews: about 2 example rows", "Your API key to anyone but the provider you chose"]],
    widths=[CW/2, CW/2]))
story.append(P("The cap is the <font name='Courier'>LLM_MAX_SAMPLE_VALUES</font> setting (default 8). The AI "
    "returns only structured suggestions (types, ordinal order, or a <b>validated</b> safe-operation plan) — "
    "it never executes code on your data.", "Small"))

story.append(P("D.3  Will any AI get TRAINED on my dataset?", "H2")); story.append(hr())
story.append(P("<b>No — PrePro Auto never trains any model on your data.</b> There is no training loop, no model "
    "fitting on your content, and no data collection in the product. The only outbound data flow that can "
    "exist is, <i>if you opt in</i>, the small schema sample above being sent to the LLM provider <b>you</b> "
    "chose, over your own API key.", "Good"))
story.append(P("Whether that <i>provider</i> retains or trains on API inputs is governed by <b>their</b> terms, "
    "not by PrePro Auto. As of their current API policies, OpenAI, Anthropic, Google (paid API), Groq and "
    "Mistral state that <b>API data is not used to train their models by default</b>. If you need an absolute "
    "guarantee, the safe path is simple:", "Body"))
story.append(P("&bull; Leave AI <b>disabled</b> (default) — the full engine still works offline.<br/>"
    "&bull; Or self-host an open model and point the OpenAI-compatible client at it.<br/>"
    "&bull; Never enable disk-persistence of keys on a shared machine; in the notebook, "
    "<font name='Courier'>set_api_key()</font> keeps the key in memory only.", "Callout"))

story.append(P("D.4  Is the &ldquo;run my own code&rdquo; (Expression) feature safe?", "H2")); story.append(hr())
story.append(P("The Transform &rarr; Expression box evaluates a single pandas expression in a <b>locked-down "
    "sandbox</b>: imports, dunder access, file/network/OS calls, loops, lambdas, and dangerous I/O methods "
    "(to_csv, read_*, .apply, .pipe, …) are blocked; only <font name='Courier'>df</font>, "
    "<font name='Courier'>pd</font>, <font name='Courier'>np</font> and a small set of safe builtins are "
    "exposed. This is safe for a local developer tool. For a multi-tenant <b>hosted</b> deployment, the code "
    "explicitly flags that expressions should be further sandboxed or disabled.", "Body"))
story.append(P("D.5  Honest summary", "H2")); story.append(hr())
story.append(P("For local/solo use (the intended mode), PrePro Auto is <b>safe and private by design</b>: your "
    "data stays on your machine, no AI is trained on it, and AI is an opt-in helper that sees only a small "
    "schema sample. For regulated or multi-user hosting, keep AI disabled (or self-hosted), persist keys via "
    "secrets, and harden the expression sandbox — the codebase calls out exactly where.", "Good"))

from pathlib import Path
output_dir = Path(__file__).resolve().parents[1] / "outputs" / "guides"
output_dir.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(
    str(output_dir / "PrePro_Auto_Technical_Guide.pdf"),
    pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=1.3*cm, bottomMargin=1.6*cm,
    title="PrePro Auto - Technical & Developer Guide", author="Shivanshu Pandey")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("PDF written.")
