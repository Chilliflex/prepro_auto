"""
Generates the PrePro Auto "Models, Honesty & Phases" guide in TWO formats:
  - PC      (A4)            -> PrePro_Auto_Models_Guide_PC.pdf
  - Mobile  (narrow phone)  -> PrePro_Auto_Models_Guide_Mobile.pdf

Content:
  1. Every stats/ML model used, why, and an HONEST verdict: is there a better
     alternative for maximum real-world accuracy? Are the fallbacks the best?
  2. A defined "best of best" upgrade tier (opt-in, heavier deps).
  3. The project explained in phases: done vs to-do, tech stack per phase, workflow.

Grounded in the actual shipped code (app/preprocessing/*, app/services/drift_service.py).
"""

from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable, KeepTogether,
)
from reportlab.lib.colors import HexColor

C_ORANGE = HexColor("#C2410C"); C_DARK = HexColor("#11161D"); C_MID = HexColor("#2D2D44")
C_BLUE = HexColor("#1D4ED8"); C_GREEN = HexColor("#15803D"); C_AMBER = HexColor("#B45309")
C_RED = HexColor("#BE123C"); C_GRAY = HexColor("#667085"); C_TEAL = HexColor("#0F766E")
C_ROW = HexColor("#F6F8FB"); C_LINE = HexColor("#E1E6EC")

# Verdict palette
V_BEST = ("Best default", C_GREEN)
V_STRONG = ("Strong", C_BLUE)
V_OK = ("Good — has a stronger option", C_AMBER)
V_FIX = ("Works, but needs a fix", C_RED)


def styles(sc):
    """Build a style sheet scaled by sc (1.0 PC, ~1.08 mobile for readability)."""
    def st(name, size, **kw):
        return ParagraphStyle(name, fontName=kw.pop("font", "Helvetica"),
                              fontSize=size*sc, leading=(kw.pop("lead", size+3))*sc, **kw)
    return {
        "coverT": st("coverT", 26, font="Helvetica-Bold", textColor=colors.white, alignment=TA_CENTER, lead=30),
        "coverS": st("coverS", 12, textColor=HexColor("#FFD1A8"), alignment=TA_CENTER, lead=16),
        "banner": st("banner", 16, font="Helvetica-Bold", textColor=colors.white, alignment=TA_CENTER, lead=20),
        "h1": st("h1", 15, font="Helvetica-Bold", textColor=C_DARK, lead=19, spaceBefore=12, spaceAfter=4),
        "h2": st("h2", 12, font="Helvetica-Bold", textColor=C_ORANGE, lead=15, spaceBefore=9, spaceAfter=2),
        "body": st("body", 9.5, textColor=C_DARK, lead=13.5, alignment=TA_JUSTIFY, spaceAfter=3),
        "small": st("small", 8.7, textColor=C_DARK, lead=12),
        "cap": st("cap", 8, font="Helvetica-Oblique", textColor=C_GRAY, alignment=TA_CENTER, lead=11),
        "mname": st("mname", 10, font="Helvetica-Bold", textColor=colors.white, lead=13),
        "tag": st("tag", 7.5, font="Helvetica-Bold", textColor=colors.white, alignment=TA_CENTER, lead=10),
        "lbl": st("lbl", 8.3, font="Helvetica-Bold", textColor=C_MID, lead=12),
        "val": st("val", 8.7, textColor=C_DARK, lead=12, alignment=TA_JUSTIFY),
        "callout": st("callout", 9, textColor=HexColor("#154360"), lead=13),
        "good": st("good", 9, textColor=HexColor("#145A32"), lead=13),
        "warn": st("warn", 9, textColor=HexColor("#6E2F0A"), lead=13),
    }


def method_card(S, CW, name, mtype, type_color, stage, why, verdict, better, when):
    vlabel, vcolor = verdict
    hdr = Table([[Paragraph(name, S["mname"]),
                  Paragraph(mtype, S["tag"])]],
                colWidths=[CW-2.4*cm, 2.4*cm])
    hdr.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),C_MID),("BACKGROUND",(1,0),(1,-1),type_color),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LEFTPADDING",(0,0),(-1,-1),8),("ROUNDEDCORNERS",[3])]))

    def row(label, val_para):
        return [Paragraph(label, S["lbl"]), val_para]
    verdict_para = Paragraph(f'<font color="#{vcolor.hexval()[2:]}"><b>{vlabel}</b></font>', S["val"])
    body = Table([
        row("Stage", Paragraph(stage, S["val"])),
        row("Why chosen", Paragraph(why, S["val"])),
        row("Verdict", verdict_para),
        row("Stronger option", Paragraph(better, S["val"])),
        row("When it matters", Paragraph(when, S["val"])),
    ], colWidths=[2.5*cm, CW-2.5*cm])
    body.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),HexColor("#FAFBFC")),
        ("BOX",(0,0),(-1,-1),0.4,C_LINE),("LINEAFTER",(0,0),(0,-1),0.4,C_LINE),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("ROWBACKGROUNDS",(0,0),(-1,-1),[HexColor("#FAFBFC"),HexColor("#F2F5F8")])]))
    return KeepTogether([hdr, body, Spacer(1, 6)])


def banner(S, CW, title):
    t = Table([[Paragraph(title, S["banner"])]], colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),C_DARK),("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10),("ROUNDEDCORNERS",[5])]))
    return t


def box(S, CW, para):
    t = Table([[para]], colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),HexColor("#D5F5E3")),
        ("BOX",(0,0),(-1,-1),0.5,C_GREEN),("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),("ROUNDEDCORNERS",[4])]))
    return t


def warnbox(S, CW, para):
    t = Table([[para]], colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),HexColor("#FDEBD0")),
        ("BOX",(0,0),(-1,-1),0.5,C_AMBER),("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),("ROUNDEDCORNERS",[4])]))
    return t


# ── Method data (grounded in the actual code) ─────────────────────────────────
METHODS = [
    ("Missingness mechanism (MCAR/MAR/MNAR)", "Statistics", C_BLUE, "Missing values",
     "Pearson corr of the is-missing indicator vs other columns (MAR); skew &gt; 2 on observed values (MNAR); else MCAR. Picks the imputation family.",
     V_STRONG,
     "Little's MCAR test (statsmodels) for a formal hypothesis test; the current check is a fast, explainable proxy.",
     "Research-grade rigor or publication; the proxy is fine for production."),
    ("Median / Mode fill (fallback)", "Statistics", C_BLUE, "Missing values",
     "Fills numeric with the median, categorical with the mode. The safe, zero-model fallback.",
     V_BEST,
     "None for a fallback. (Model-based imputers are more accurate but can fail; a fallback must be safe, not fancy.)",
     "Low missing rate / well-behaved columns. This is the best *fallback*, not the most accurate imputer."),
    ("KNN imputation (sklearn KNNImputer, k=5)", "ML", C_GREEN, "Missing values",
     "Borrows values from the k most similar complete rows. Uses inter-column relationships.",
     V_OK,
     "missForest = IterativeImputer with an ExtraTrees/RandomForest estimator — usually the most accurate general imputer on mixed real-world data, and scale-invariant (KNN is sensitive to scaling).",
     "Nonlinear relationships, mixed numeric+categorical, or when accuracy matters more than speed."),
    ("MICE (sklearn IterativeImputer)", "ML", C_GREEN, "Missing values",
     "Models each incomplete column as a regression on all others, iterating to convergence (BayesianRidge by default). Gold standard for MAR.",
     V_STRONG,
     "Swap the estimator to ExtraTrees/RandomForest (= missForest) to capture nonlinearity; BayesianRidge only models linear relationships.",
     "Complex MAR with nonlinear structure."),
    ("Indicator + fill (MNAR)", "Statistics", C_BLUE, "Missing values",
     "Adds a 0/1 was-missing flag then fills — preserves informative missingness.",
     V_BEST, "None — this is the correct, standard treatment for MNAR.",
     "Whenever missingness itself is predictive (e.g. income left blank by high earners)."),

    ("IQR / Tukey fence (k=1.5, 3.0)", "Statistics", C_BLUE, "Outliers",
     "Flags values beyond Q1-k*IQR / Q3+k*IQR. Distribution-free, universally understood.",
     V_BEST, "None for univariate; it is the field standard. (Apply on a robust/log scale for very skewed columns.)",
     "Every numeric column — the default univariate detector."),
    ("Modified z-score / Hampel (MAD, 3.5)", "Statistics", C_BLUE, "Outliers",
     "0.6745*(x-median)/MAD. Robust z-score that existing outliers can't mask.",
     V_BEST, "None — MAD-based detection is the robust standard, strictly better than mean+std z-scores.",
     "Skewed columns or when a few extremes would hide each other."),
    ("Isolation Forest (n=200, auto)", "ML (unsup.)", C_GREEN, "Outliers",
     "Finds whole ROWS anomalous in combination across numeric columns.",
     V_OK,
     "COPOD / ECOD (PyOD) — parameter-free, deterministic, and top-ranked on tabular anomaly benchmarks; LOF for local-density outliers. Isolation Forest is a solid default but not always the most accurate.",
     "High-stakes multivariate anomaly detection on complex data."),

    ("Normality gate: Shapiro-Wilk / KS", "Statistics", C_BLUE, "Scaling",
     "Shapiro-Wilk (n&lt;5000) / KS (n&ge;5000) decides if a column is Gaussian, which dictates the scaler.",
     V_BEST, "None — these are the correct normality tests for their sample-size regimes.",
     "Every numeric column before scaling."),
    ("Standard/Robust/MinMax/Box-Cox/Yeo-Johnson/log1p", "Stats/sklearn", C_TEAL, "Scaling",
     "The scaler is chosen deterministically from the column's shape. Field-standard toolkit.",
     V_STRONG,
     "Add QuantileTransformer (map to normal/uniform) for arbitrarily nasty distributions, and RankGauss for neural nets — both force normality more aggressively than power transforms.",
     "Heavy non-normality, fat tails, or downstream deep-learning models."),

    ("Pearson / Spearman redundancy (|r|&ge;0.85)", "Statistics", C_BLUE, "Correlation",
     "Finds linearly/monotonically redundant numeric pairs; suggests dropping one.",
     V_OK,
     "Mutual Information (sklearn) captures NONLINEAR dependence Pearson misses; VIF (statsmodels) quantifies multicollinearity properly for regression.",
     "Nonlinear redundancy or linear-model stability (VIF)."),
    ("Leakage: ID-uniqueness (0.90), target-leak (|r|&ge;0.95)", "Heuristic", C_GRAY, "Correlation",
     "Flags near-unique IDs, constants, and features almost perfectly correlated with the target.",
     V_OK,
     "Adversarial validation (train a classifier to separate train vs test) catches subtler leakage and distribution-specific IDs.",
     "Competitions / production where subtle leakage is costly."),

    ("Encoding: label/ordinal/one-hot/frequency", "ML prep", C_GREEN, "Encoding",
     "Cardinality-routed: boolean&rarr;label, ordered&rarr;ordinal, few&rarr;one-hot, many&rarr;frequency. Standard and safe.",
     V_BEST, "None for these four — the routing is correct. (Hashing or learned embeddings for extreme cardinality.)",
     "Most categorical columns."),
    ("Target (mean) encoding", "ML prep", C_GREEN, "Encoding",
     "Replaces each category with its mean target. Compact &amp; predictive for medium/high cardinality.",
     V_FIX,
     "IMPLEMENTATION GAP: the code computes PLAIN per-category means (no cross-fold / smoothing) despite the UI label saying '5-fold'. Use K-fold out-of-fold encoding or M-estimate/James-Stein smoothing (category_encoders), or CatBoost ordered target encoding — the current form can leak the target and overfit rare categories.",
     "Any time target encoding is used on real data — fix before relying on it."),

    ("Drift: PSI + Kolmogorov-Smirnov", "Statistics", C_BLUE, "Monitoring",
     "Population Stability Index + KS per column; banded stable/moderate/significant. Banking-standard.",
     V_OK,
     "Wasserstein distance &amp; Jensen-Shannon divergence are more robust than PSI's fixed binning; a classifier-based domain detector (AUC of train-vs-new) catches MULTIVARIATE drift that per-column tests miss.",
     "Multivariate or subtle drift; production model monitoring."),
]

UPGRADE_TIER = [
    ("Imputation", "missForest = IterativeImputer(estimator=ExtraTreesRegressor)", "scikit-learn (no new dep)"),
    ("Outliers (multivariate)", "COPOD / ECOD / LOF", "pyod"),
    ("Scaling", "QuantileTransformer, RankGauss", "scikit-learn (no new dep)"),
    ("Correlation", "Mutual Information, VIF", "scikit-learn / statsmodels"),
    ("Encoding (target)", "K-fold / smoothed / CatBoost ordered target encoding", "category_encoders"),
    ("Drift", "Wasserstein, Jensen-Shannon, classifier-based drift", "scipy (have) + scikit-learn"),
    ("MCAR test", "Little's MCAR test", "statsmodels"),
]

PHASES = [
    ("Phase 0 — Build the engine", "DONE",
     "Five HITL cleaning stages, profiler, 18 transforms, drift, 3 interfaces (notebook bridge, web workbench, REST API).",
     "Python 3.10-3.12, FastAPI + uvicorn, pandas, scikit-learn, scipy, SQLAlchemy + SQLite, reportlab, vanilla HTML/CSS/JS.",
     "Upload &rarr; profile &rarr; clean (decision cards) &rarr; transform &rarr; export. One engine drives all three interfaces."),
    ("Phase 1 — Polish &amp; trust", "DONE",
     "auto-run stages, contextual decision cards, professional UI, privacy/PII masking, transform-only reproducible pipeline, 278+ tests, CI, docs, PyPI.",
     "Same stack + app/services/privacy.py, GitHub Actions CI, pytest, PyPI/twine, reportlab/LaTeX docs.",
     "Harden every path; nothing surprises a real user; outputs are reproducible and auditable."),
    ("Phase 2 — Validate (YOU ARE HERE)", "TO DO",
     "Test on 5-10 real public datasets in example notebooks; ship a single-instance hosted demo; record a demo GIF; write 2-3 blog posts; gather the first 50-100 users + feedback.",
     "Jupyter notebooks, Hugging Face Spaces or Railway (Docker), container/gVisor isolation for the expression sandbox, ScreenToGif/Kap, dev.to/Medium, Reddit/HN.",
     "Prove demand cheaply BEFORE building infrastructure. Each later phase is gated on traction here."),
    ("Phase 3 — Productize (free vs paid)", "TO DO",
     "Define the open-core boundary; comparison vs pandas-profiling/great_expectations/evidently; docs site; the 'best of best' model upgrade tier as opt-in.",
     "MkDocs-Material (docs), pyod / category_encoders / statsmodels (opt-in model upgrades), feature flags.",
     "Keep the core MIT/free; design the paid layer (hosted, collaboration, compliance, scale, support)."),
    ("Phase 4 — Hosted Pro (open-core SaaS)", "TO DO",
     "Multi-user hosted workbench handling tens-hundreds concurrent: accounts, isolation, billing.",
     "Postgres, S3/object storage, Celery + Redis (already stubbed in app/workers), Auth (FastAPI-Users/Clerk/Auth0), RBAC, Stripe, per-job containers, Sentry + Prometheus/Grafana, Terraform, Render/Fly.io/AWS.",
     "Each job runs in an isolated worker with memory caps; sandbox hardened/disabled for untrusted input; per-tenant data isolation."),
    ("Phase 5 — Scale + ML + partnerships", "TO DO",
     "Out-of-core for &gt;2 GB; the 'best of best' models; a thin baseline-model step; later AutoML only on demand; OEM/partnership/licensing.",
     "Dask or Polars (out-of-core), pyod/category_encoders/missForest (accuracy tier), XGBoost/LightGBM + sklearn CV (baseline), FLAML/AutoGluon (only if demand), Kubernetes autoscaling.",
     "Scale horizontally toward thousands only when consistently hitting hundreds concurrent. Add ML only when users ask and a hosted offering exists."),
]


def content(S, CW):
    s = []
    # Cover
    cov = Table([[Paragraph("PrePro Auto", S["coverT"])],
                 [Paragraph("Models, Honest Evaluation &amp; Project Phases", S["coverS"])]],
                colWidths=[CW])
    cov.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),C_DARK),("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("TOPPADDING",(0,0),(-1,-1),22),("BOTTOMPADDING",(0,0),(-1,-1),22),("ROUNDEDCORNERS",[8])]))
    s += [Spacer(1, 0.4*cm), cov, Spacer(1, 0.3*cm)]
    s.append(Paragraph("Every statistical / ML method PrePro Auto uses, with an <b>honest verdict</b> on "
        "whether a stronger alternative exists for maximum real-world accuracy; a defined <b>best-of-best "
        "upgrade tier</b>; and the project broken into <b>phases</b> with the tech stack and workflow for each.",
        S["body"]))
    s.append(Paragraph("v1.0.0 &middot; grounded in the actual shipped source &middot; Shivanshu Pandey", S["cap"]))
    s.append(Spacer(1, 0.2*cm))

    # Honest summary first
    s.append(banner(S, CW, "Honest answers, up front"))
    s.append(Spacer(1, 0.2*cm))
    s.append(box(S, CW, Paragraph("<b>Are the methods good?</b> Yes — they are field-standard, well-chosen "
        "<b>defaults</b> optimised for robustness, speed, interpretability and zero-config. They are not naive.",
        S["good"])))
    s.append(warnbox(S, CW, Paragraph("<b>Are all fallbacks 'the best'?</b> The fallbacks (median / mode) are the "
        "best <i>safe</i> fallbacks — they can never be catastrophically wrong. They are deliberately <b>not</b> "
        "the most accurate; a fallback's job is safety, not peak accuracy. So 'best fallback' &ne; 'best accuracy'.",
        S["warn"])))
    s.append(box(S, CW, Paragraph("<b>Is there a better alternative?</b> For several stages, yes — for maximum "
        "accuracy on hard real data. They are heavier and need extra libraries, so they belong in an <b>opt-in "
        "'best of best' tier</b>, not as defaults. See the upgrade table. One item is a real <b>fix</b>, not just "
        "an upgrade: target encoding currently uses plain means (leak risk).", S["good"])))
    s.append(PageBreak())

    # Section 1: methods
    s.append(banner(S, CW, "Section 1 — Every model, and is it the best?"))
    s.append(Spacer(1, 0.25*cm))
    last_stage = None
    for (name, mtype, tc, stage, why, verdict, better, when) in METHODS:
        if stage != last_stage:
            s.append(Paragraph(stage, S["h2"])); last_stage = stage
        s.append(method_card(S, CW, name, mtype, tc, stage, why, verdict, better, when))
    s.append(PageBreak())

    # Section 2: upgrade tier
    s.append(banner(S, CW, "Section 2 — The 'best of best' upgrade tier (opt-in)"))
    s.append(Spacer(1, 0.25*cm))
    s.append(Paragraph("These maximise accuracy on difficult real-world data. They trade speed and extra "
        "dependencies for accuracy, so they should ship as an <b>optional</b> high-accuracy mode — the safe "
        "defaults stay the defaults.", S["body"]))
    rows = [[Paragraph("<b>Stage</b>", S["lbl"]), Paragraph("<b>Best-of-best method</b>", S["lbl"]),
             Paragraph("<b>Library</b>", S["lbl"])]]
    for a, b, c in UPGRADE_TIER:
        rows.append([Paragraph(a, S["val"]), Paragraph(b, S["val"]), Paragraph(c, S["val"])])
    t = Table(rows, colWidths=[CW*0.26, CW*0.50, CW*0.24])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),C_MID),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),0.4,C_LINE),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,C_ROW])]))
    s.append(t)
    s.append(Spacer(1, 0.2*cm))
    s.append(warnbox(S, CW, Paragraph("<b>Priority fix (not just an upgrade):</b> implement real K-fold / smoothed "
        "target encoding. The current plain-mean version can leak the target into features and overfit rare "
        "categories — the one place the engine is not yet best-practice.", S["warn"])))
    s.append(Paragraph("<b>Design rule:</b> defaults stay safe, fast and dependency-light; the upgrade tier is a "
        "high-accuracy switch for users who want it. Never force heavy models on everyone — that would slow the "
        "tool and bloat the install.", S["callout"]))
    s.append(PageBreak())

    # Section 3: phases
    s.append(banner(S, CW, "Section 3 — Project phases: done, to-do, stack, workflow"))
    s.append(Spacer(1, 0.25*cm))
    for (title, status, done, stack, flow) in PHASES:
        scolor = C_GREEN if status == "DONE" else C_AMBER
        hdr = Table([[Paragraph(title, S["mname"]), Paragraph(status, S["tag"])]],
                    colWidths=[CW-2.4*cm, 2.4*cm])
        hdr.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),C_MID),("BACKGROUND",(1,0),(1,-1),scolor),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
            ("LEFTPADDING",(0,0),(-1,-1),8),("ROUNDEDCORNERS",[3])]))
        body = Table([
            [Paragraph("What", S["lbl"]), Paragraph(done, S["val"])],
            [Paragraph("Tech stack", S["lbl"]), Paragraph(stack, S["val"])],
            [Paragraph("Workflow", S["lbl"]), Paragraph(flow, S["val"])],
        ], colWidths=[2.3*cm, CW-2.3*cm])
        body.setStyle(TableStyle([("BOX",(0,0),(-1,-1),0.4,C_LINE),("LINEAFTER",(0,0),(0,-1),0.4,C_LINE),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
            ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
            ("ROWBACKGROUNDS",(0,0),(-1,-1),[HexColor("#FAFBFC"),HexColor("#F2F5F8")])]))
        s.append(KeepTogether([hdr, body, Spacer(1, 7)]))
    s.append(Spacer(1, 0.15*cm))
    s.append(box(S, CW, Paragraph("<b>One-line plan:</b> the product (Phases 0-1) is complete; your next job is "
        "<b>Phase 2 — validation</b> (real datasets, hosted demo, first users). Add the best-of-best models and "
        "build SaaS scale only once real usage pulls you there.", S["good"])))
    return s


def footer(c, doc, label):
    c.saveState()
    c.setFillColor(C_DARK); c.rect(0, 0, doc.pagesize[0], 0.8*cm, fill=1, stroke=0)
    c.setFont("Helvetica", 6.8); c.setFillColor(colors.white)
    c.drawString(doc.leftMargin, 0.28*cm, f"PrePro Auto - Models & Phases ({label})")
    c.drawRightString(doc.pagesize[0]-doc.leftMargin, 0.28*cm, f"p{doc.page}")
    c.setStrokeColor(C_ORANGE); c.setLineWidth(1.5)
    c.line(doc.leftMargin, doc.pagesize[1]-0.45*cm, doc.pagesize[0]-doc.leftMargin, doc.pagesize[1]-0.45*cm)
    c.restoreState()


def build(out, page, margin, sc, label):
    S = styles(sc)
    CW = page[0] - 2*margin
    doc = SimpleDocTemplate(out, pagesize=page, leftMargin=margin, rightMargin=margin,
                            topMargin=0.9*cm, bottomMargin=1.1*cm,
                            title="PrePro Auto - Models & Phases", author="Shivanshu Pandey")
    doc.build(content(S, CW), onFirstPage=lambda c, d: footer(c, d, label),
              onLaterPages=lambda c, d: footer(c, d, label))
    print("wrote", out)


if __name__ == "__main__":
    from reportlab.lib.pagesizes import A4
    from pathlib import Path
    OUT = Path(__file__).resolve().parents[1] / "outputs" / "guides"
    OUT.mkdir(parents=True, exist_ok=True)
    # PC: A4
    build(str(OUT / "PrePro_Auto_Models_Guide_PC.pdf"), A4, 1.6*cm, 1.0, "PC / A4")
    # Mobile: narrow phone-friendly page (~432 x 768 pt), small margins, slightly larger text
    build(str(OUT / "PrePro_Auto_Models_Guide_Mobile.pdf"), (432, 768), 0.7*cm, 1.06, "Mobile")
