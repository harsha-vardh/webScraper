import streamlit as st
import bs4 as bs
import urllib.request
import re
import nltk
import heapq
import PyPDF2
from io import BytesIO

# ----------------------- NLTK SETUP CLASS -----------------------
class NLTKInitializer:
    """Handles one-time NLTK setup."""

    @staticmethod
    def initialize():
        nltk.download('punkt')
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords')


# ----------------------- CORE SUMMARIZER CLASS -----------------------
class FrequencySummarizer:
    """Implements frequency-based extractive summarization."""

    def __init__(self, language: str = 'english', max_sentence_length: int = 30):
        self.language = language
        self.max_sentence_length = max_sentence_length
        self.stopwords = nltk.corpus.stopwords.words(language)

    def _clean_text(self, article_text: str):
        # Remove citation/reference numbers like [1], [2], etc.
        article_text = re.sub(r'\[[0-9]*\]', ' ', article_text)
        # Normalize extra whitespaces
        article_text = re.sub(r'\s+', ' ', article_text)

        # Keep only letters for word frequency calculation
        formatted_article_text = re.sub('[^a-zA-Z]', ' ', article_text)
        formatted_article_text = re.sub(r'\s+', ' ', formatted_article_text)

        return article_text, formatted_article_text

    def _calculate_word_frequencies(self, formatted_article_text: str):
        word_frequencies = {}
        for word in nltk.word_tokenize(formatted_article_text):
            if word.lower() not in self.stopwords:
                word_frequencies[word] = word_frequencies.get(word, 0) + 1

        if not word_frequencies:
            return {}

        maximum_frequency = max(word_frequencies.values())
        for word in word_frequencies.keys():
            word_frequencies[word] = word_frequencies[word] / maximum_frequency

        return word_frequencies

    def _score_sentences(self, sentences, word_frequencies):
        sentence_scores = {}
        for sent in sentences:
            for word in nltk.word_tokenize(sent.lower()):
                if word in word_frequencies:
                    if len(sent.split(' ')) < self.max_sentence_length:
                        sentence_scores[sent] = sentence_scores.get(sent, 0) + word_frequencies[word]
        return sentence_scores

    def summarize(self, article_text: str, summary_length: int) -> str:
        if not article_text or not article_text.strip():
            return "⚠️ Not enough readable text to summarize."

        # Cleaning text
        cleaned_text, formatted_article_text = self._clean_text(article_text)

        # Tokenization
        sentence_list = nltk.sent_tokenize(cleaned_text)

        # Word frequency
        word_frequencies = self._calculate_word_frequencies(formatted_article_text)

        if not word_frequencies:
            return "⚠️ Not enough readable text to summarize."

        # Sentence scoring
        sentence_scores = self._score_sentences(sentence_list, word_frequencies)

        # Generate summary
        summary_sentences = heapq.nlargest(summary_length, sentence_scores, key=sentence_scores.get)
        summary = ' '.join(summary_sentences)
        return summary or "⚠️ Not enough readable text to summarize."


# ----------------------- CONTENT EXTRACTOR CLASSES -----------------------
class WebpageTextExtractor:
    """Fetches and extracts readable text from a webpage."""

    def __init__(self, url: str):
        self.url = url
        self.headers = {
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/120.0.0.0 Safari/537.36'
            )
        }

    def fetch_text(self) -> str:
        if not self.url.strip():
            return ""

        req = urllib.request.Request(self.url, headers=self.headers)
        scraped_data = urllib.request.urlopen(req)
        article = scraped_data.read()

        parsed_article = bs.BeautifulSoup(article, 'lxml')
        paragraphs = parsed_article.find_all('p')

        article_text = " ".join([p.text for p in paragraphs])
        return article_text


class PDFTextExtractor:
    """Extracts text content from an uploaded PDF file."""

    def __init__(self, uploaded_file):
        self.uploaded_file = uploaded_file

    def extract_text(self) -> str:
        if self.uploaded_file is None:
            return ""

        pdf_reader = PyPDF2.PdfReader(BytesIO(self.uploaded_file.read()))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        return text


# ----------------------- UI HELPER CLASS -----------------------
class SummaryStats:
    """Utility to compute and display summary statistics."""

    @staticmethod
    def compute(original: str, summary: str):
        orig_words = len(original.split())
        summ_words = len(summary.split())
        compression = round((1 - summ_words / max(orig_words, 1)) * 100, 1)
        return orig_words, summ_words, compression

    @staticmethod
    def render(original: str, summary: str):
        orig_words, summ_words, compression = SummaryStats.compute(original, summary)

        st.markdown("#### 📊 Summary Stats")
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
            st.markdown(
                f'<span class="metric-badge">Compressed: {compression}%</span>',
                unsafe_allow_html=True
            )


# ----------------------- MAIN APP CLASS -----------------------
class SummarizerApp:
    """Streamlit app wrapper using OOP structure."""

    def __init__(self):
        NLTKInitializer.initialize()
        self.summarizer = FrequencySummarizer()

    # ---------- PAGE & STYLE ----------
    def configure_page(self):
        st.set_page_config(
            page_title="Text & PDF Summarizer",
            page_icon="🧠",
            layout="wide"
        )

    def inject_css(self):
        st.markdown(
            """
            <style>
            .stApp {
                background: radial-gradient(circle at top left, #1f2933 0, #020617 50%, #020617 100%);
                color: #e5e7eb;
                font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            }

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

    # ---------- HEADER ----------
    def render_header(self):
        col_logo, col_title = st.columns([1, 5])
        with col_logo:
            st.markdown("### 🧠")
        with col_title:
            st.markdown("## Text & PDF Summarizer")
            st.caption("Summarize any **web article** or **PDF document** using classic NLP extractive summarization.")
        st.markdown("---")

    # ---------- SIDEBAR ----------
    def render_sidebar(self):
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
        return summary_length

    # ---------- MAIN WEB FLOW ----------
    def handle_webpage_flow(self, summary_length: int):
        url = st.text_input(
            "Enter URL to summarize:",
            "https://www.geeksforgeeks.org/machine-learning/neural-networks-a-beginners-guide/",
            help="Paste any public article URL here."
        )

        summarize_web = st.button("🚀 Summarize Webpage", use_container_width=True)

        if summarize_web:
            if not url.strip():
                st.warning("Please enter a valid URL.")
                return

            with st.spinner("Fetching and summarizing webpage content..."):
                try:
                    extractor = WebpageTextExtractor(url)
                    article_text = extractor.fetch_text()

                    if not article_text.strip():
                        st.warning("⚠️ No readable text found in this webpage.")
                        return

                    summary = self.summarizer.summarize(article_text, summary_length)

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

                    SummaryStats.render(article_text, summary)
                    st.caption("✅ You can select and copy the summary above.")

                except Exception as e:
                    st.error(f"❌ Error: {e}")

    # ---------- MAIN PDF FLOW ----------
    def handle_pdf_flow(self, summary_length: int):
        uploaded_file = st.file_uploader(
            "Upload a PDF file to summarize",
            type=['pdf'],
            help="Large PDFs may take a few seconds to process."
        )

        if uploaded_file is not None:
            st.markdown(
                '<p class="small-hint">Tip: Try with your notes, reports, or chapters.</p>',
                unsafe_allow_html=True
            )
            if st.button("🚀 Summarize PDF", use_container_width=True):
                with st.spinner("Reading and summarizing PDF content..."):
                    try:
                        extractor = PDFTextExtractor(uploaded_file)
                        text = extractor.extract_text()

                        if not text.strip():
                            st.warning("⚠️ No readable text found in the PDF.")
                            return

                        summary = self.summarizer.summarize(text, summary_length)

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

                        SummaryStats.render(text, summary)

                    except Exception as e:
                        st.error(f"❌ Error reading PDF: {e}")

    # ---------- SIDE PANEL INFO ----------
    def render_side_info(self):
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

    # ---------- MAIN RUN ----------
    def run(self):
        self.configure_page()
        self.inject_css()
        self.render_header()

        summary_length = self.render_sidebar()

        main_col, side_col = st.columns([2.2, 1.2])

        with main_col:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)

            option = st.radio(
                "Choose input type:",
                ("🌐 Webpage URL", "📄 PDF Upload"),
                horizontal=True
            )

            if option == "🌐 Webpage URL":
                self.handle_webpage_flow(summary_length)
            else:
                self.handle_pdf_flow(summary_length)

            st.markdown('</div>', unsafe_allow_html=True)

        with side_col:
            self.render_side_info()


# ----------------------- ENTRY POINT -----------------------
if __name__ == "__main__":
    app = SummarizerApp()
    app.run()
