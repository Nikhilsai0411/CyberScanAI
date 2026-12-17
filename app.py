import html
import json
import re

import streamlit as st

from analyzer import Analyzer, ROOT, read_document, redact

st.set_page_config(page_title='CyberScan AI', page_icon='🛡️', layout='wide')

VERDACERT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@1,6..72,400;1,6..72,500&display=swap');

:root {
    --bg: #f7f4ed;
    --bg-alt: #efeae0;
    --paper: #fffdf7;
    --bg-deep: #1a1a17;
    --accent: #1f4634;
    --accent-deep: #15311f;
    --accent-soft: #e4ebe5;
    --accent-ink: #f7f4ed;
    --ink: #1a1a17;
    --ink-2: #3a3a35;
    --ink-3: #66665e;
    --ink-4: #9a9a90;
    --rule: #d9d3c4;
    --rule-soft: #e6e0d1;
    --danger: #8a3a2a;
    --sans: "Geist", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --serif: "Newsreader", Georgia, serif;
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;
}

html, body, [class*="css"] {
    font-family: var(--sans);
    color: var(--ink);
}

.stApp {
    background-color: var(--bg);
}

.block-container,
div[data-testid="stMainBlockContainer"] {
    max-width: 1200px;
    padding-top: 4.75rem !important;
    padding-bottom: 3rem !important;
}

/* Hide Streamlit chrome clutter while keeping clean layout */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(247, 244, 237, 0.86);
    backdrop-filter: saturate(140%) blur(10px);
    border-bottom: 1px solid var(--rule-soft);
}

/* Sticky Editorial Top Strip */
.vc-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 0 1rem 0;
    border-bottom: 1px solid var(--rule-soft);
    margin-bottom: 2rem;
    flex-wrap: wrap;
    gap: 0.75rem;
}
.vc-wordmark {
    font-family: var(--sans);
    font-size: 1.25rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
}
.vc-wordmark span {
    color: var(--accent);
}
.vc-nav-right {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.vc-mono-pill {
    font-family: var(--mono);
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.3rem 0.7rem;
    border-radius: 4px;
    border: 1px solid var(--rule);
    background: var(--paper);
    color: var(--ink-2);
}

/* Hero Section */
.vc-hero {
    margin-bottom: 1.8rem;
}
.vc-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-family: var(--mono);
    font-size: 0.72rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--ink-3);
    margin-bottom: 0.85rem;
}
.vc-eyebrow::before {
    content: "";
    display: inline-block;
    width: 18px;
    height: 1px;
    background: var(--ink-3);
}
.vc-display {
    font-family: var(--sans);
    font-size: clamp(2rem, 4vw, 3.25rem);
    font-weight: 500;
    line-height: 1.04;
    letter-spacing: -0.025em;
    color: var(--ink);
    margin: 0 0 0.75rem 0;
}
.vc-display em {
    font-family: var(--serif);
    font-style: italic;
    font-weight: 400;
    color: var(--accent);
}
.vc-lead {
    font-size: 1.02rem;
    line-height: 1.55;
    color: var(--ink-2);
    max-width: 720px;
    margin: 0;
}

/* Editorial Input Frame */
.vc-frame {
    background: var(--bg-alt);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 1.15rem 1.25rem;
    margin: 1rem 0 1.25rem 0;
}
.vc-paper {
    background: var(--paper);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 0 rgba(0, 0, 0, 0.02);
}
.vc-doc-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
}
.vc-doc-code {
    font-family: var(--mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-3);
}
.vc-doc-name {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--ink);
    margin-top: 0.2rem;
}

/* Native Streamlit Widget Polish */
div.stButton > button,
div.stDownloadButton > button {
    border-radius: 4px !important;
    height: 44px !important;
    font-family: var(--sans) !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.005em !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}
div.stButton > button[kind="primary"] {
    background-color: var(--accent) !important;
    color: var(--accent-ink) !important;
    border: 1px solid var(--accent) !important;
}
div.stButton > button[kind="primary"]:hover {
    background-color: var(--accent-deep) !important;
    border-color: var(--accent-deep) !important;
}
div.stButton > button:not([kind="primary"]),
div.stDownloadButton > button {
    background-color: var(--paper) !important;
    color: var(--ink) !important;
    border: 1px solid var(--rule) !important;
}
div.stButton > button:not([kind="primary"]):hover,
div.stDownloadButton > button:hover {
    border-color: var(--ink) !important;
    color: var(--accent) !important;
}
div[data-testid="stFileUploader"] section {
    background-color: var(--paper) !important;
    border: 1px dashed var(--rule) !important;
    border-radius: 4px !important;
}
textarea, input, div[data-baseweb="select"] > div {
    background-color: var(--paper) !important;
    border-color: var(--rule) !important;
    border-radius: 4px !important;
    color: var(--ink) !important;
}

/* 4-Column Contiguous Summary Band (VerdaCert Pricing/How Grid Style) */
.vc-kpi-band {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border: 1px solid var(--rule);
    border-radius: 4px;
    background: var(--paper);
    overflow: hidden;
    margin: 0.75rem 0 1.75rem 0;
}
@media (max-width: 900px) {
    .vc-kpi-band { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
    .vc-kpi-band { grid-template-columns: 1fr; }
}
.vc-kpi-cell {
    padding: 1.2rem 1.25rem;
    border-right: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.45rem;
}
.vc-kpi-cell:last-child {
    border-right: none;
}
.vc-kpi-idx {
    font-family: var(--mono);
    font-size: 0.7rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink-3);
}
.vc-kpi-val {
    font-family: var(--sans);
    font-size: 1.5rem;
    font-weight: 500;
    letter-spacing: -0.025em;
    line-height: 1.15;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
}
.vc-kpi-sub {
    font-family: var(--serif);
    font-style: italic;
    font-size: 0.92rem;
    color: var(--ink-2);
    line-height: 1.35;
}
.vc-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    width: fit-content;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-family: var(--mono);
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.vc-badge-ok {
    background: var(--accent-soft);
    color: var(--accent);
}
.vc-badge-warn {
    background: #f5e6e2;
    color: var(--danger);
}

/* Section Headers */
.vc-sec-head {
    margin: 0.4rem 0 0.9rem 0;
}
.vc-sec-title {
    font-size: 1.35rem;
    font-weight: 500;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0;
}
.vc-sec-title em {
    font-family: var(--serif);
    font-style: italic;
    font-weight: 400;
    color: var(--accent);
}

/* Proof Document Cards */
.vc-proof-wrap {
    background: var(--bg-alt);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 1rem;
    margin-bottom: 1.5rem;
}
.vc-proof-card {
    background: var(--paper);
    border: 1px solid var(--rule);
    border-left: 3px solid var(--accent);
    border-radius: 3px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 1px 0 rgba(0, 0, 0, 0.02);
}
.vc-proof-card:last-child {
    margin-bottom: 0;
}
.vc-proof-sentence {
    font-size: 0.98rem;
    line-height: 1.6;
    color: var(--ink);
    margin: 0;
}
mark.vc-hit {
    background: var(--accent-soft);
    color: var(--accent-deep);
    padding: 0.08rem 0.34rem;
    border-radius: 3px;
    font-weight: 600;
    border-bottom: 1px solid rgba(31, 70, 52, 0.35);
}
.vc-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
    margin-top: 0.6rem;
}
.vc-chip {
    font-family: var(--mono);
    font-size: 0.7rem;
    padding: 0.16rem 0.52rem;
    border-radius: 3px;
    background: var(--bg);
    color: var(--ink-2);
    border: 1px solid var(--rule);
}

/* Key Information Shared-Border Grid */
.vc-info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    border-top: 1px solid var(--rule);
    border-left: 1px solid var(--rule);
    background: var(--paper);
    border-radius: 4px;
    overflow: hidden;
}
.vc-info-cell {
    padding: 0.85rem 1rem;
    border-right: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
}
.vc-info-key {
    font-family: var(--mono);
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-3);
    margin-bottom: 0.25rem;
}
.vc-info-val {
    font-size: 0.94rem;
    font-weight: 500;
    color: var(--ink);
    word-break: break-word;
}

/* Candidate Ranking & Numbered Actions */
.vc-cand-box {
    background: var(--paper);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 1rem 1.1rem;
    margin-bottom: 1.25rem;
}
.vc-cand-row {
    margin-bottom: 0.7rem;
}
.vc-cand-row:last-child {
    margin-bottom: 0;
}
.vc-cand-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.88rem;
    color: var(--ink);
    margin-bottom: 0.28rem;
}
.vc-cand-pct {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--accent);
    font-weight: 500;
}
.vc-cand-track {
    background: var(--accent-soft);
    border-radius: 2px;
    height: 6px;
    overflow: hidden;
}
.vc-cand-fill {
    background: var(--accent);
    height: 100%;
}
.vc-step-list {
    border-top: 1px solid var(--rule);
    background: var(--paper);
    border-left: 1px solid var(--rule);
    border-right: 1px solid var(--rule);
    border-radius: 4px;
    overflow: hidden;
}
.vc-step-item {
    display: grid;
    grid-template-columns: 38px 1fr;
    gap: 0.65rem;
    align-items: start;
    padding: 0.75rem 0.95rem;
    border-bottom: 1px solid var(--rule);
}
.vc-step-num {
    font-family: var(--serif);
    font-style: italic;
    font-size: 1.35rem;
    line-height: 1;
    color: var(--accent);
}
.vc-step-body {
    font-size: 0.9rem;
    line-height: 1.48;
    color: var(--ink-2);
}

/* Dark Forest Grid Band Footer (VerdaCert #for-agents style) */
.vc-dark-band {
    margin-top: 2.25rem;
    background-color: var(--accent-deep);
    background-image:
        radial-gradient(circle at 88% 20%, rgba(120, 180, 140, 0.18), transparent 45%),
        linear-gradient(to right, rgba(255, 255, 255, 0.04) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(255, 255, 255, 0.04) 1px, transparent 1px);
    background-size: auto, 32px 32px, 32px 32px;
    border-radius: 6px;
    padding: 1.25rem 1.5rem;
    color: var(--accent-ink);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}
.vc-dark-eyebrow {
    font-family: var(--mono);
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: rgba(247, 244, 237, 0.7);
}
.vc-dark-copy {
    font-size: 0.95rem;
    color: var(--accent-ink);
    margin-top: 0.25rem;
}
</style>
"""
st.markdown(VERDACERT_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_analyzer():
    return Analyzer()


def highlight_proof_html(sentence: str, terms: list[str]) -> str:
    if not terms:
        return html.escape(sentence)
    sorted_terms = sorted(set(terms), key=len, reverse=True)
    pattern = re.compile('|'.join(re.escape(t) for t in sorted_terms), re.IGNORECASE)
    out = []
    pos = 0
    for m in pattern.finditer(sentence):
        if m.start() > pos:
            out.append(html.escape(sentence[pos : m.start()]))
        out.append(f'<mark class="vc-hit">{html.escape(m.group(0))}</mark>')
        pos = m.end()
    if pos < len(sentence):
        out.append(html.escape(sentence[pos:]))
    return ''.join(out)


def format_txt_report(r: dict) -> str:
    lines = [
        'CYBERSCAN AI — COMPLAINT TRIAGE REPORT',
        '=' * 44,
        f"Possible Cyberattack : {r['category']}",
        f"Confidence Score     : {r['score']:.1%}",
        f"Calculated Loss      : {r.get('financial_loss', 'Not reported')}",
        f"Secondary Attack     : {r['secondary_attack']}",
        f"AI Triage Model      : {r.get('llm_model') or 'Rule-based fallback'}",
        '',
        'Case Summary:',
        f"  {r.get('summary') or 'Not generated'}",
        '',
        'Extracted Proof:',
    ]
    if r.get('proof'):
        for item in r['proof']:
            reason = f" — {item['reason']}" if item.get('reason') else ''
            lines.append(f"  * {item['sentence']}  [Proof: {', '.join(item['terms'])}{reason}]")
    else:
        lines.append('  None matched')
    lines.extend(['', 'Key Extracted Information:'])
    if r['information']:
        for k, v in r['information'].items():
            val = '; '.join(v) if isinstance(v, list) else str(v)
            lines.append(f'  {k}: {val}')
    else:
        lines.append('  No structured entities extracted')
    lines.extend(['', 'Top 3 Candidate Categories:'])
    for item in r['top_three']:
        lines.append(f"  - {item['category']}: {item['score']:.1%}")
    lines.extend(['', 'Recommended Actions:'])
    for a in r['actions']:
        lines.append(f'  - {a}')
    return '\n'.join(lines)


st.markdown(
    """
    <div class="vc-nav">
        <div class="vc-wordmark">CyberScan<span>.</span>AI</div>
        <div class="vc-nav-right">
            <span class="vc-mono-pill">OCR: EN • TE • HI</span>
            <span class="vc-mono-pill">12 Attack Classes</span>
        </div>
    </div>
    <div class="vc-hero">
        <div class="vc-eyebrow">Offline Cybercrime Complaint Triage</div>
        <h1 class="vc-display">Identify attacks &amp; extract <em>verified proof</em> in seconds.</h1>
        <p class="vc-lead">
            Upload a complaint PDF or screenshot, paste incident text, or test a sample.
            Every document is processed locally—extracting only the supporting proof, key entities, and calculated financial loss.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if 'upload_key' not in st.session_state:
    st.session_state.upload_key = 0


def clear_analysis():
    for k in ['text', 'result']:
        st.session_state.pop(k, None)


OCR_LANGUAGES = {
    'Auto (English + Telugu + Hindi)': 'eng+tel+hin',
    'English': 'eng',
    'Telugu + English': 'tel+eng',
    'Hindi + English': 'hin+eng',
}

ctrl_left, ctrl_lang, ctrl_right = st.columns([3.6, 2.2, 0.9])
with ctrl_left:
    input_mode = st.radio(
        'Input method',
        ['Upload PDF / Image', 'Paste Complaint Text', 'Try Built-in Sample'],
        horizontal=True,
        label_visibility='collapsed',
    )
with ctrl_lang:
    ocr_label = st.selectbox(
        'OCR Language',
        list(OCR_LANGUAGES.keys()),
        index=0,
        label_visibility='collapsed',
        disabled=(input_mode == 'Paste Complaint Text'),
    )
    ocr_lang = OCR_LANGUAGES[ocr_label]
with ctrl_right:
    if st.button('Reset', use_container_width=True):
        k = st.session_state.upload_key + 1
        st.session_state.clear()
        st.session_state.upload_key = k
        st.rerun()

use_ai = st.checkbox(
    'Use fine-tuned Ollama AI (`cyberscan-qwen3b`) for attack classification, proof extraction & summary',
    value=True,
)

doc_bytes = None
doc_name = None

if input_mode == 'Upload PDF / Image':
    f = st.file_uploader(
        'Upload complaint document (PDF, PNG, JPG, JPEG)',
        type=['pdf', 'png', 'jpg', 'jpeg'],
        key=f'file_{st.session_state.upload_key}',
        on_change=clear_analysis,
    )
    if f:
        doc_bytes = f.getvalue()
        doc_name = f.name
elif input_mode == 'Try Built-in Sample':
    samples_dir = ROOT / 'samples'
    sample_files = sorted([p.name for p in samples_dir.iterdir() if p.is_file()]) if samples_dir.is_dir() else []
    if sample_files:
        selected = st.selectbox('Select sample complaint', sample_files, on_change=clear_analysis)
        doc_bytes = (samples_dir / selected).read_bytes()
        doc_name = selected
    else:
        st.info('No sample files found in samples/.')
else:
    pasted = st.text_area(
        'Paste complaint text',
        height=170,
        placeholder='Paste suspicious email, SMS, chat log, or complaint narrative...',
        key='pasted_input',
    )
    if st.button('Analyze Complaint →', type='primary'):
        if pasted.strip():
            redacted = redact(pasted.strip())
            st.session_state.text = redacted
            with st.spinner('Analyzing complaint & extracting proof...'):
                st.session_state.result = get_analyzer().analyze(redacted, use_llm=use_ai)
        else:
            st.warning('Please enter complaint text before analyzing.')

if doc_bytes is not None and doc_name is not None:
    st.markdown('<div class="vc-frame">', unsafe_allow_html=True)
    doc_col, btn_col = st.columns([2.4, 1])
    with doc_col:
        st.markdown(
            f"""
            <div class="vc-paper vc-doc-meta">
                <div>
                    <div class="vc-doc-code">READY FOR LOCAL TRIAGE</div>
                    <div class="vc-doc-name">{html.escape(doc_name)}</div>
                </div>
                <span class="vc-mono-pill">{len(doc_bytes) / 1024:.1f} KB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with btn_col:
        st.write('')
        if st.button('Analyze Complaint →', type='primary', use_container_width=True):
            st.session_state.pop('result', None)
            try:
                bar = st.progress(0)
                text = read_document(doc_bytes, doc_name, bar.progress, lang=ocr_lang)
                st.session_state.text = text
                with st.spinner('Extracting semantic proof & case summary...'):
                    st.session_state.result = get_analyzer().analyze(text, use_llm=use_ai)
                bar.empty()
            except Exception as e:
                st.error(f'Analysis failed: {e}')
    st.markdown('</div>', unsafe_allow_html=True)

if 'result' in st.session_state:
    r = st.session_state.result
    badge_cls = 'vc-badge-ok' if r.get('supported') else 'vc-badge-warn'
    badge_txt = 'Supported by Proof' if r.get('supported') else 'Insufficient Proof'
    loss_val = r.get('financial_loss', 'Not reported')
    loss_detail = ', '.join(r['information'].get('Financial loss', [])) or 'No monetary loss found'

    st.markdown(
        f"""
        <div class="vc-kpi-band">
            <div class="vc-kpi-cell">
                <div class="vc-kpi-idx">01 / Detected Attack</div>
                <div class="vc-kpi-val">{html.escape(r['category'])}</div>
                <span class="vc-badge {badge_cls}">{badge_txt}</span>
            </div>
            <div class="vc-kpi-cell">
                <div class="vc-kpi-idx">02 / Confidence</div>
                <div class="vc-kpi-val">{r['score']:.1%}</div>
                <div class="vc-kpi-sub">{'AI + ML triage estimate' if r.get('llm_model') else 'ML triage estimate'}</div>
            </div>
            <div class="vc-kpi-cell">
                <div class="vc-kpi-idx">03 / Financial Loss</div>
                <div class="vc-kpi-val">{html.escape(loss_val)}</div>
                <div class="vc-kpi-sub">{html.escape(loss_detail)}</div>
            </div>
            <div class="vc-kpi-cell">
                <div class="vc-kpi-idx">04 / Secondary Vector</div>
                <div class="vc-kpi-val" style="font-size:1.12rem;">{html.escape(r['secondary_attack'])}</div>
                <div class="vc-kpi-sub">{html.escape(r['explanation'])}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_main, right_side = st.columns([1.45, 1], gap='large')

    with left_main:
        if r.get('summary'):
            llm_tag = f'AI SUMMARY • {r["llm_model"]}' if r.get('llm_model') else 'CASE SUMMARY'
            st.markdown(
                f"""
                <div class="vc-paper" style="margin-bottom:1.25rem;">
                    <div class="vc-doc-code" style="color:var(--accent);">{html.escape(llm_tag)}</div>
                    <p style="margin:0.4rem 0 0 0;font-size:0.98rem;line-height:1.55;color:var(--ink);">
                        {html.escape(r['summary'])}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="vc-sec-head"><div class="vc-eyebrow">Supporting Evidence</div>'
            '<h3 class="vc-sec-title">Extracted <em>proof</em> from the complaint</h3></div>',
            unsafe_allow_html=True,
        )
        proof_items = r.get('proof') or []
        if proof_items:
            cards_html = []
            for item in proof_items:
                highlighted = highlight_proof_html(item['sentence'], item['terms'])
                chips = ''.join(f'<span class="vc-chip">{html.escape(t)}</span>' for t in item['terms'])
                reason_html = (
                    f'<div style="font-size:0.82rem;color:var(--accent);margin-top:0.45rem;font-weight:500;">'
                    f'{html.escape(item["reason"])}</div>'
                    if item.get('reason')
                    else ''
                )
                cards_html.append(
                    f'<div class="vc-proof-card">'
                    f'<p class="vc-proof-sentence">{highlighted}</p>'
                    f'{reason_html}'
                    f'<div class="vc-chip-row">{chips}</div>'
                    f'</div>'
                )
            st.markdown(f'<div class="vc-proof-wrap">{"".join(cards_html)}</div>', unsafe_allow_html=True)
        else:
            st.info('No explicit attack proof sentences were found in the document.')

        st.markdown(
            '<div class="vc-sec-head"><div class="vc-eyebrow">Case Identifiers</div>'
            '<h3 class="vc-sec-title">Useful <em>key information</em></h3></div>',
            unsafe_allow_html=True,
        )
        if r['information']:
            cells = []
            for k, v in r['information'].items():
                val = '; '.join(v) if isinstance(v, list) else str(v)
                cells.append(
                    f'<div class="vc-info-cell">'
                    f'<div class="vc-info-key">{html.escape(k)}</div>'
                    f'<div class="vc-info-val">{html.escape(val)}</div>'
                    f'</div>'
                )
            st.markdown(f'<div class="vc-info-grid">{"".join(cells)}</div>', unsafe_allow_html=True)
        else:
            st.caption('No structured identifiers (IDs, URLs, phones, UPI IDs, or amounts) were present.')

    with right_side:
        st.markdown(
            '<div class="vc-sec-head"><div class="vc-eyebrow">Classification</div>'
            '<h3 class="vc-sec-title">Top <em>candidates</em></h3></div>',
            unsafe_allow_html=True,
        )
        cand_rows = []
        for item in r['top_three']:
            pct = max(0.0, min(100.0, item['score'] * 100.0))
            cand_rows.append(
                f'<div class="vc-cand-row">'
                f'<div class="vc-cand-head"><span>{html.escape(item["category"])}</span>'
                f'<span class="vc-cand-pct">{pct:.1f}%</span></div>'
                f'<div class="vc-cand-track"><div class="vc-cand-fill" style="width:{pct:.1f}%"></div></div>'
                f'</div>'
            )
        st.markdown(f'<div class="vc-cand-box">{"".join(cand_rows)}</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="vc-sec-head"><div class="vc-eyebrow">Response Checklist</div>'
            '<h3 class="vc-sec-title">Recommended <em>actions</em></h3></div>',
            unsafe_allow_html=True,
        )
        step_rows = []
        for idx, action in enumerate(r['actions'], start=1):
            step_rows.append(
                f'<div class="vc-step-item">'
                f'<div class="vc-step-num">{idx:02d}</div>'
                f'<div class="vc-step-body">{html.escape(action)}</div>'
                f'</div>'
            )
        st.markdown(f'<div class="vc-step-list">{"".join(step_rows)}</div>', unsafe_allow_html=True)

        st.write('')
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                'Download JSON',
                json.dumps(r, ensure_ascii=False, indent=2),
                'cyberscan_analysis.json',
                'application/json',
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                'Download TXT',
                format_txt_report(r),
                'cyberscan_analysis.txt',
                'text/plain',
                use_container_width=True,
            )

    if 'text' in st.session_state:
        st.write('')
        with st.expander('Raw Extracted Text (optional OCR correction)'):
            st.text_area('Edit text and click Reanalyze if OCR misread any word', key='text', height=180)
            if st.button('Reanalyze Edited Text'):
                st.session_state.result = get_analyzer().analyze(st.session_state.text, use_llm=use_ai)
                st.rerun()

st.markdown(
    """
    <div class="vc-dark-band">
        <div>
            <div class="vc-dark-eyebrow">Privacy-First Local Architecture</div>
            <div class="vc-dark-copy">
                OCR, credential redaction, entity extraction, and classification run 100% locally on this machine.
                Triage results are not forensic findings—verify reports before official filing.
            </div>
        </div>
        <span class="vc-mono-pill" style="background:rgba(247,244,237,0.1);color:#f7f4ed;border-color:rgba(247,244,237,0.28);">
            HELPLINE 1930 • CYBERCRIME.GOV.IN
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
