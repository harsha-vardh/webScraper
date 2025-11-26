import streamlit as st
import bs4 as bs
import urllib.request
import re
import nltk
import heapq
import PyPDF2
from io import BytesIO

# ----------------------- NLTK SETUP -----------------------
nltk.download('punkt')
nltk.download('stopwords')

# ----------------------- SUMMARIZER FUNCTION -----------------------
def summarize_text(article_text, summary_length):
    # Cleaning text
    article_text = re.sub(r'\[[0-9]*\]', ' ', article_text)
    article_text = re.sub(r'\s+', ' ', article_text)
    formatted_article_text = re.sub('[^a-zA-Z]', ' ', article_text)
    formatted_article_text = re.sub(r'\s+', ' ', formatted_article_text)

    # Tokenization
    sentence_list = nltk.sent_tokenize(article_text)
    stopwords = nltk.corpus.stopwords.words('english')

    # Word frequency
    word_frequencies = {}
    for word in nltk.word_tokenize(formatted_article_text):
        if word.lower() not in stopwords:
            word_frequencies[word] = word_frequencies.get(word, 0) + 1

    if not word_frequencies:
        return "⚠️ Not enough readable text to summarize."

    maximum_frequency = max(word_frequencies.values())
    for word in word_frequencies.keys():
        word_frequencies[word] = word_frequencies[word] / maximum_frequency

    # Sentence scoring
    sentence_scores = {}
    for sent in sentence_list:
        for word in nltk.word_tokenize(sent.lower()):
            if word in word_frequencies.keys():
                if len(sent.split(' ')) < 30:
                    sentence_scores[sent] = sentence_scores.get(sent, 0) + word_frequencies[word]

    # Generate summary
    summary_sentences = heapq.nlargest(summary_length, sentence_scores, key=sentence_scores.get)
    summary = ' '.join(summary_sentences)
    return summary

# ----------------------- PAGE CONFIG -----------------------
st.set_page_config(
    page_title="Text & PDF Summarizer",
    page_icon="🧠",
    layout="wide"
)

# ----------------------- CUSTOM CSS -----------------------
st.markdown(
    """
    <style>
    /* Make the main background softer */
    .stApp {
        background: radial-gradient(circle at top left, #1f2933 0, #020617 50%, #020617 100%);
        color: #e5e7eb;
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Card style */
    .glass-card {
        background: rgba(15, 23, 42, 0.85);
        border-radius: 18px;
        padding: 20px 24px;
        border: 1px solid rgba(148, 163, 184, 0.35);
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.8);
    }

    .summary-box {
        background: rgba(15, 118, 110, 0.1);
        border-left: 4px solid #14b8a6;
        padding: 18px 18px;
        border-radius: 12px;
        color: #e5e7eb;
    }

    .metric-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.6);
        margin-right: 6px;
        font-size: 12px;
        color: #cbd5f5;
        background: rgba(15, 23, 42, 0.7);
    }

    .small-hint {
        font-size: 12px;
        color: #9ca3af;
    }

    .stRadio > label {
        font-weight: 600;
    }

    .stSlider > div > div > div {
        color: #e5e7eb !important;
    }

    a {
        color: #38bdf8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------- HEADER -----------------------
col_logo, col_title = st.columns([1, 5])
with col_logo:
    st.markdown("### 🧠")
with col_title:
    st.markdown("## Text & PDF Summarizer")
    st.caption("Summarize any **web article** or **PDF document** using classic NLP extractive summarization.")

st.markdown("---")

# ----------------------- SIDEBAR SETTINGS -----------------------
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    st.write("Customize your summary preferences here.")

    summary_length = st.slider(
        "Number of sentences in summary",
        3, 50, 12,
        help="More sentences → longer summary."
    )

    st.markdown("### 💡 Tips")
    st.markdown(
        "- For long PDFs, try 10–20 sentences.\n"
        "- For small articles, 3–8 sentences works well.\n"
        "- You can copy your summary directly into your notes."
    )

    st.markdown("---")
    st.markdown("### 🔍 Sample URLs")
    st.markdown(
        "- Wikipedia articles\n"
        "- Blog posts\n"
        "- News articles"
    )

# ----------------------- MAIN LAYOUT -----------------------
main_col, side_col = st.columns([2.2, 1.2])

with main_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)

    option = st.radio(
        "Choose input type:",
        ("🌐 Webpage URL", "📄 PDF Upload"),
        horizontal=True
    )

    if option == "🌐 Webpage URL":
        url = st.text_input(
            "Enter URL to summarize:",
            "https://www.geeksforgeeks.org/machine-learning/neural-networks-a-beginners-guide/",
            help="Paste any public article URL here."
        )

        summarize_web = st.button("🚀 Summarize Webpage", use_container_width=True)

        if summarize_web:
            if not url.strip():
                st.warning("Please enter a valid URL.")
            else:
                with st.spinner("Fetching and summarizing webpage content..."):
                    try:
                        headers = {
                            'User-Agent': (
                                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                                'AppleWebKit/537.36 (KHTML, like Gecko) '
                                'Chrome/120.0.0.0 Safari/537.36'
                            )
                        }
                        req = urllib.request.Request(url, headers=headers)
                        scraped_data = urllib.request.urlopen(req)
                        article = scraped_data.read()

                        parsed_article = bs.BeautifulSoup(article, 'lxml')
                        paragraphs = parsed_article.find_all('p')

                        article_text = " ".join([p.text for p in paragraphs])

                        if not article_text.strip():
                            st.warning("⚠️ No readable text found in this webpage.")
                        else:
                            summary = summarize_text(article_text, summary_length)

                            # Tabs for Summary & Preview
                            tab1, tab2 = st.tabs(["🧾 Summary", "📄 Original Preview"])

                            with tab1:
                                st.markdown("#### Generated Summary")
                                st.markdown('<div class="summary-box">', unsafe_allow_html=True)
                                st.write(summary)
                                st.markdown('</div>', unsafe_allow_html=True)

                            with tab2:
                                st.markdown("#### First 30 lines of original content")
                                preview = "\n".join(article_text.split("\n")[:30])
                                st.text_area(
                                    "Original Text (preview)",
                                    value=preview,
                                    height=250
                                )

                            # Metrics
                            st.markdown("#### 📊 Summary Stats")
                            orig_words = len(article_text.split())
                            summ_words = len(summary.split())
                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                st.markdown(
                                    f'<span class="metric-badge">Original: {orig_words} words</span>',
                                    unsafe_allow_html=True
                                )
                            with col_b:
                                st.markdown(
                                    f'<span class="metric-badge">Summary: {summ_words} words</span>',
                                    unsafe_allow_html=True
                                )
                            with col_c:
                                compression = round((1 - summ_words / max(orig_words, 1)) * 100, 1)
                                st.markdown(
                                    f'<span class="metric-badge">Compressed: {compression}%</span>',
                                    unsafe_allow_html=True
                                )

                            st.caption("✅ You can select and copy the summary above.")

                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    elif option == "📄 PDF Upload":
        uploaded_file = st.file_uploader(
            "Upload a PDF file to summarize",
            type=['pdf'],
            help="Large PDFs may take a few seconds to process."
        )

        if uploaded_file is not None:
            st.markdown('<p class="small-hint">Tip: Try with your notes, reports, or chapters.</p>',
                        unsafe_allow_html=True)
            if st.button("🚀 Summarize PDF", use_container_width=True):
                with st.spinner("Reading and summarizing PDF content..."):
                    try:
                        pdf_reader = PyPDF2.PdfReader(BytesIO(uploaded_file.read()))
                        text = ""
                        for page in pdf_reader.pages:
                            text += page.extract_text() or ""

                        if not text.strip():
                            st.warning("⚠️ No readable text found in the PDF.")
                        else:
                            summary = summarize_text(text, summary_length)

                            tab1, tab2 = st.tabs(["🧾 Summary", "📄 Original Preview"])

                            with tab1:
                                st.markdown("#### Generated Summary")
                                st.markdown('<div class="summary-box">', unsafe_allow_html=True)
                                st.write(summary)
                                st.markdown('</div>', unsafe_allow_html=True)

                            with tab2:
                                st.markdown("#### First 30 lines of original content")
                                preview = "\n".join(text.split("\n")[:30])
                                st.text_area(
                                    "Original Text (preview)",
                                    value=preview,
                                    height=250
                                )

                            # Metrics
                            st.markdown("#### 📊 Summary Stats")
                            orig_words = len(text.split())
                            summ_words = len(summary.split())
                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                st.markdown(
                                    f'<span class="metric-badge">Original: {orig_words} words</span>',
                                    unsafe_allow_html=True
                                )
                            with col_b:
                                st.markdown(
                                    f'<span class="metric-badge">Summary: {summ_words} words</span>',
                                    unsafe_allow_html=True
                                )
                            with col_c:
                                compression = round((1 - summ_words / max(orig_words, 1)) * 100, 1)
                                st.markdown(
                                    f'<span class="metric-badge">Compressed: {compression}%</span>',
                                    unsafe_allow_html=True
                                )

                    except Exception as e:
                        st.error(f"❌ Error reading PDF: {e}")

    st.markdown('</div>', unsafe_allow_html=True)  # close glass-card

with side_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### ℹ️ About this App")
    st.write(
        "This app uses a **frequency-based extractive summarization** technique.\n\n"
        "It finds the most important sentences based on word importance and "
        "builds a concise summary from them."
    )

    st.markdown("---")
    st.markdown("### ✨ Use Cases")
    st.markdown(
        "- Revision of long PDF notes\n"
        "- Quick overview of articles\n"
        "- Skim research papers / reports"
    )

    st.markdown("---")
    st.markdown("### ✅ Status")
    st.success("Ready to summarize your content!")
    st.markdown('</div>', unsafe_allow_html=True)
