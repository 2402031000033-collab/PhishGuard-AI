"""
PhishGuard AI - Streamlit Application for Phishing Website Detection.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import (
    URL_STRUCTURAL_FEATURES,
    analyze_risk_signals,
    extract_url_features,
    inspect_webpage,
)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"

st.set_page_config(
    page_title="PhishGuard AI | Phishing Website Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling for a clean cybersecurity dashboard look
st.markdown(
    """
    <style>
    .verdict-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .verdict-safe {
        background: rgba(16, 185, 129, 0.12);
        border-color: #10b981;
    }
    .verdict-danger {
        background: rgba(239, 68, 68, 0.14);
        border-color: #ef4444;
    }
    .verdict-warn {
        background: rgba(245, 158, 11, 0.14);
        border-color: #f59e0b;
    }
    .signal-box {
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 4px solid;
        background: rgba(255, 255, 255, 0.03);
    }
    .signal-high { border-color: #ef4444; }
    .signal-medium { border-color: #f59e0b; }
    .signal-safe { border-color: #10b981; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    url_model = joblib.load(MODELS_DIR / "url_model.joblib")
    full_bundle = joblib.load(MODELS_DIR / "full_model.joblib")
    with open(MODELS_DIR / "tld_prob_map.json", "r", encoding="utf-8") as f:
        tld_map = json.load(f)
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return url_model, full_bundle, tld_map, metrics


def predict_single_url(url_model, tld_map: dict[str, float], raw_url: str) -> tuple[float, dict]:
    """Return (phishing_probability, extracted_features_dict)."""
    feats = extract_url_features(raw_url, tld_prob_map=tld_map)
    row = {"URL": feats["normalized_url"]}
    for col in URL_STRUCTURAL_FEATURES:
        row[col] = feats[col]
    df_row = pd.DataFrame([row])
    # Model label: 0 = Phishing, 1 = Legitimate
    probs = url_model.predict_proba(df_row)[0]
    phishing_prob = float(probs[0])
    return phishing_prob, feats


def render_risk_gauge(phishing_prob: float):
    score_pct = round(phishing_prob * 100, 1)
    bar_color = "#10b981" if score_pct < 35 else ("#f59e0b" if score_pct < 60 else "#ef4444")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score_pct,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Phishing Risk Score", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.15)"},
                    {"range": [35, 60], "color": "rgba(245, 158, 11, 0.15)"},
                    {"range": [60, 100], "color": "rgba(239, 68, 68, 0.15)"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 2},
                    "thickness": 0.75,
                    "value": score_pct,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def main():
    models_ready = (
        (MODELS_DIR / "url_model.joblib").exists()
        and (MODELS_DIR / "full_model.joblib").exists()
        and (MODELS_DIR / "metrics.json").exists()
    )

    if not models_ready:
        st.title("🛡️ PhishGuard AI")
        st.warning("Trained model artifacts were not found in `models/`.")
        if st.button("Train PhishGuard AI Models Now", type="primary"):
            with st.spinner("Training AI models on PhiUSIIL dataset (this takes ~15-30 seconds)..."):
                from src.train import train_all

                train_all()
            st.success("Training complete! Reloading...")
            st.rerun()
        st.stop()

    url_model, full_bundle, tld_map, metrics = load_models()

    # Sidebar
    with st.sidebar:
        st.title("🛡️ PhishGuard AI")
        st.caption("AI-Powered Phishing & Fake Website Detector")
        st.divider()

        ds = metrics["dataset"]
        url_m = metrics["models"]["url_only_hybrid"]
        hgb_m = metrics["models"]["full_hist_gradient_boosting"]

        st.subheader("System Overview")
        col1, col2 = st.columns(2)
        col1.metric("Dataset URLs", f"{ds['total_rows']:,}")
        col2.metric("Features", f"{ds['total_features']}")
        col1.metric("URL AI Acc.", f"{url_m['accuracy']*100:.2f}%")
        col2.metric("Full AI Acc.", f"{hgb_m['accuracy']*100:.2f}%")

        st.divider()
        risk_threshold = st.slider(
            "Phishing Alert Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="URLs with a phishing probability above this threshold are flagged as Dangerous.",
        )

        st.divider()
        st.caption("Quick Test Presets")
        if st.button("Test Safe: github.com", use_container_width=True):
            st.session_state["preset_url"] = "https://www.github.com"
        if st.button("Test Safe: wikipedia.org", use_container_width=True):
            st.session_state["preset_url"] = "https://www.wikipedia.org"
        if st.button("Test Suspicious: IP + Login", use_container_width=True):
            st.session_state["preset_url"] = "http://192.168.1.45/secure-paypal-login/verify?id=883921"
        if st.button("Test Suspicious: Subdomain Spoof", use_container_width=True):
            st.session_state["preset_url"] = "http://account.verify.update.paypal-security-check.tk/signin"

    st.title("🛡️ PhishGuard AI — Phishing Website Detection")
    st.markdown(
        "Detect potentially dangerous, deceptive, or fake websites in real time using "
        "Machine Learning trained on **235,795+ URLs** from the **PhiUSIIL Phishing URL Dataset**."
    )

    tab_scan, tab_batch, tab_insights = st.tabs(
        ["🔍 Live URL Scanner", "📂 Batch CSV Scanner", "📊 Model & Dataset Insights"]
    )

    # TAB 1: LIVE URL SCANNER
    with tab_scan:
        default_url = st.session_state.get("preset_url", "https://www.google.com")
        c_input, c_btn = st.columns([4, 1])
        with c_input:
            url_input = st.text_input(
                "Enter Website URL to Analyze",
                value=default_url,
                placeholder="https://example.com/login",
            )
        with c_btn:
            st.write("")
            st.write("")
            analyze_clicked = st.button("Analyze URL", type="primary", use_container_width=True)

        deep_inspect = st.checkbox(
            "Enable Deep Webpage Inspection (fetch live HTML to check forms, password fields, iFrames & title)",
            value=False,
        )

        if analyze_clicked or url_input:
            if not url_input.strip():
                st.info("Enter a valid URL above to scan.")
            else:
                phishing_prob, feats = predict_single_url(url_model, tld_map, url_input)
                html_info = None
                if deep_inspect and analyze_clicked:
                    with st.spinner("Fetching webpage metadata safely (read-only)..."):
                        html_info = inspect_webpage(feats["normalized_url"])

                is_phishing = phishing_prob >= risk_threshold
                is_borderline = (risk_threshold - 0.15) <= phishing_prob < risk_threshold

                col_left, col_right = st.columns([1.4, 1])

                with col_left:
                    if is_phishing:
                        st.markdown(
                            f"""
                            <div class="verdict-card verdict-danger">
                                <h3>🚨 PHISHING / DANGEROUS WEBSITE DETECTED</h3>
                                <p><strong>URL:</strong> <code>{feats['normalized_url']}</code></p>
                                <p>PhishGuard AI estimates a <strong>{phishing_prob*100:.1f}%</strong> probability that this website is malicious or deceptive. Do not enter credentials or personal information.</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    elif is_borderline:
                        st.markdown(
                            f"""
                            <div class="verdict-card verdict-warn">
                                <h3>⚠️ SUSPICIOUS WEBSITE — PROCEED WITH CAUTION</h3>
                                <p><strong>URL:</strong> <code>{feats['normalized_url']}</code></p>
                                <p>PhishGuard AI detected moderate risk (<strong>{phishing_prob*100:.1f}%</strong>). Verify the domain and SSL certificate before trusting this site.</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="verdict-card verdict-safe">
                                <h3>✅ LIKELY LEGITIMATE WEBSITE</h3>
                                <p><strong>URL:</strong> <code>{feats['normalized_url']}</code></p>
                                <p>PhishGuard AI estimates a <strong>{(1 - phishing_prob)*100:.1f}%</strong> legitimacy confidence (Phishing risk: {phishing_prob*100:.1f}%).</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("URL Length", feats["URLLength"])
                    m2.metric("HTTPS", "Yes" if feats["IsHTTPS"] else "No")
                    m3.metric("Subdomains", feats["NoOfSubDomain"])
                    m4.metric("TLD Legit Score", f"{feats['TLDLegitimateProb']:.3f}")

                with col_right:
                    st.plotly_chart(render_risk_gauge(phishing_prob), use_container_width=True)

                # Heuristic & Security Signals
                st.subheader("🔎 Security Signals & Risk Breakdown")
                signals = analyze_risk_signals(feats["normalized_url"], feats, html_info)
                for sig in signals:
                    icon = "🔴" if sig["level"] == "high" else ("🟡" if sig["level"] == "medium" else "🟢")
                    css_cls = f"signal-{sig['level']}"
                    st.markdown(
                        f"""
                        <div class="signal-box {css_cls}">
                            <strong>{icon} {sig['title']}</strong><br/>
                            <small>{sig['detail']}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if html_info:
                    st.subheader("🌐 Live Webpage Inspection")
                    if html_info.get("success"):
                        h1, h2, h3, h4 = st.columns(4)
                        h1.metric("HTTP Status", html_info["status_code"])
                        h2.metric("Password Field", "Yes" if html_info["HasPasswordField"] else "No")
                        h3.metric("External Form", "Yes" if html_info["HasExternalFormSubmit"] else "No")
                        h4.metric("iFrames", html_info["NoOfiFrame"])
                        st.caption(f"Page Title: **{html_info['title']}** | Final URL: `{html_info['final_url']}`")
                    else:
                        st.warning(f"Could not fetch live webpage: {html_info.get('error')}")

                with st.expander("View Extracted URL Structural Features"):
                    feat_df = pd.DataFrame(
                        [{"Feature": k, "Value": feats[k]} for k in URL_STRUCTURAL_FEATURES]
                    )
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # TAB 2: BATCH CSV SCANNER
    with tab_batch:
        st.subheader("📂 Batch Website / CSV Scanner")
        st.markdown(
            "Upload a CSV file containing a `URL` column (or a full PhiUSIIL-formatted CSV) "
            "to scan multiple websites at once."
        )
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            st.write(f"Loaded **{len(batch_df):,}** rows.")

            full_cols = full_bundle["feature_cols"]
            has_full_features = all(c in batch_df.columns for c in full_cols)
            url_col_name = next((c for c in batch_df.columns if c.lower() == "url"), None)

            if has_full_features:
                st.info("Detected all 50 PhiUSIIL features — using **Full-Feature AI Model**.")
                probs = full_bundle["model"].predict_proba(batch_df[full_cols])[:, 0]
            elif url_col_name:
                st.info(f"Detected `{url_col_name}` column — using **URL-Only Hybrid AI Model**.")
                extracted_rows = []
                for u in batch_df[url_col_name].astype(str):
                    f_dict = extract_url_features(u, tld_prob_map=tld_map)
                    row = {"URL": f_dict["normalized_url"]}
                    for col in URL_STRUCTURAL_FEATURES:
                        row[col] = f_dict[col]
                    extracted_rows.append(row)
                feat_input_df = pd.DataFrame(extracted_rows)
                probs = url_model.predict_proba(feat_input_df)[:, 0]
            else:
                st.error("CSV must contain either a `URL` column or the full PhiUSIIL feature columns.")
                probs = None

            if probs is not None:
                result_df = batch_df.copy()
                result_df["Phishing_Risk_Pct"] = (probs * 100).round(2)
                result_df["AI_Verdict"] = [
                    "PHISHING" if p >= risk_threshold else "LEGITIMATE" for p in probs
                ]

                phish_count = int((probs >= risk_threshold).sum())
                legit_count = len(probs) - phish_count

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Total Scanned", f"{len(probs):,}")
                b2.metric("Phishing Detected", f"{phish_count:,}")
                b3.metric("Legitimate", f"{legit_count:,}")
                b4.metric("Phishing Rate", f"{(phish_count / len(probs) * 100):.1f}%")

                pie_fig = px.pie(
                    names=["Phishing", "Legitimate"],
                    values=[phish_count, legit_count],
                    color=["Phishing", "Legitimate"],
                    color_discrete_map={"Phishing": "#ef4444", "Legitimate": "#10b981"},
                    hole=0.45,
                    title="Batch Scan Distribution",
                )
                st.plotly_chart(pie_fig, use_container_width=True)

                display_cols = (
                    [url_col_name, "AI_Verdict", "Phishing_Risk_Pct"]
                    if url_col_name
                    else ["AI_Verdict", "Phishing_Risk_Pct"]
                )
                st.dataframe(result_df[display_cols].head(500), use_container_width=True)

                csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Full Predictions CSV",
                    data=csv_bytes,
                    file_name="phishguard_predictions.csv",
                    mime="text/csv",
                )

    # TAB 3: MODEL & DATASET INSIGHTS
    with tab_insights:
        st.subheader("📊 Model Evaluation & PhiUSIIL Dataset Insights")

        model_rows = []
        name_map = {
            "url_only_hybrid": "URL-Only Hybrid (TF-IDF + Structural)",
            "full_random_forest": "Full-Feature Random Forest",
            "full_hist_gradient_boosting": "Full-Feature HistGradientBoosting",
        }
        for key, m in metrics["models"].items():
            model_rows.append(
                {
                    "Model": name_map.get(key, key),
                    "Accuracy": f"{m['accuracy']*100:.2f}%",
                    "Phishing Precision": f"{m['phishing_precision']*100:.2f}%",
                    "Phishing Recall": f"{m['phishing_recall']*100:.2f}%",
                    "Phishing F1": f"{m['phishing_f1']*100:.2f}%",
                    "ROC-AUC": f"{m['roc_auc']:.4f}",
                }
            )
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

        c_cm, c_fi = st.columns(2)

        with c_cm:
            selected_model_key = st.selectbox(
                "Confusion Matrix Model",
                options=list(metrics["models"].keys()),
                format_func=lambda k: name_map.get(k, k),
            )
            cm = metrics["models"][selected_model_key]["confusion_matrix"]
            cm_fig = px.imshow(
                cm,
                x=["Pred: Phishing (0)", "Pred: Legit (1)"],
                y=["Actual: Phishing (0)", "Actual: Legit (1)"],
                text_auto=True,
                color_continuous_scale="Blues",
                title="Test Set Confusion Matrix (20% Holdout)",
            )
            st.plotly_chart(cm_fig, use_container_width=True)

        with c_fi:
            fi_df = pd.DataFrame(metrics["top_features"]).sort_values("importance", ascending=True)
            fi_fig = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                title="Top 15 Most Important Features (Random Forest)",
                labels={"importance": "Importance", "feature": "Feature"},
            )
            st.plotly_chart(fi_fig, use_container_width=True)

        st.divider()
        st.subheader("PhiUSIIL Dataset Statistics")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Legitimate URLs", f"{ds['legitimate_count']:,}")
        d2.metric("Phishing URLs", f"{ds['phishing_count']:,}")
        d3.metric("HTTPS in Legit", f"{ds['legitimate_https_pct']:.1f}%")
        d4.metric("HTTPS in Phishing", f"{ds['phishing_https_pct']:.1f}%")

        tld_df = pd.DataFrame(
            [{"TLD": k, "Count": v} for k, v in ds["top_tlds"].items()]
        )
        tld_fig = px.bar(tld_df, x="TLD", y="Count", title="Top 10 TLDs in Dataset")
        st.plotly_chart(tld_fig, use_container_width=True)


if __name__ == "__main__":
    main()
