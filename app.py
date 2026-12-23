"""Smart News Analyzer - demo app.   Run with:  streamlit run app.py
The app uses the small models we trained ourselves, so it works without a GPU or internet."""
import io, json, os, re, urllib.request, zipfile
from collections import Counter, defaultdict
import nltk, numpy as np, pandas as pd, spacy, streamlit as st, torch
import torch.nn as nn
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from spacy import displacy

st.set_page_config(page_title="Smart News Analyzer", page_icon="📰", layout="wide")
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
PATTERNS = {
    "Money": r"[$£€]\s?\d[\d,]*(?:\.\d+)?\s?(?:bn|m|k|million|billion|trillion)?\b",
    "Percentages": r"\d+(?:\.\d+)?\s?(?:%|per cent|percent)",
    "Dates": rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s(?:{MONTHS})(?:\s\d{{4}})?\b|\b(?:{MONTHS})\s\d{{1,2}},\s\d{{4}}\b",
}
RAG_THRESHOLD = 0.23      # chosen on validation questions in the notebook (Step 13)


def download_data():
    """Download the BBC News articles from the authors' GitHub page (only once)."""
    url = "https://raw.githubusercontent.com/derekgreene/bbc-datasets/master/raw/bbc-fulltext.zip"
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()))
    rows = []
    for name in sorted(n for n in archive.namelist() if re.fullmatch(r"bbc/\w+/\d+\.txt", n)):
        parts = [p.strip() for p in archive.read(name).decode("utf-8", errors="replace").split("\n") if p.strip()]
        rows.append({"category": name.split("/")[1], "title": parts[0], "lead": parts[1], "body": " ".join(parts[2:])})
    os.makedirs("data", exist_ok=True)
    pd.DataFrame(rows).to_csv("data/bbc_news.csv", index=False, encoding="utf-8")


# ---------- attention model that rewrites dates (same class as in the notebook) ----------
class DateModel(nn.Module):
    def __init__(self, n_src, n_tgt=15, emb=32, hid=96):
        super().__init__()
        self.src_emb, self.tgt_emb = nn.Embedding(n_src, emb, padding_idx=0), nn.Embedding(n_tgt, emb, padding_idx=0)
        self.encoder = nn.GRU(emb, hid, batch_first=True)
        self.decoder = nn.GRU(emb + hid, hid, batch_first=True)
        self.W, self.v, self.out = nn.Linear(hid * 2, hid), nn.Linear(hid, 1, bias=False), nn.Linear(hid, n_tgt)

    @torch.no_grad()
    def translate(self, ids):
        enc, h = self.encoder(self.src_emb(torch.tensor([ids])))
        prev, out = torch.tensor([1]), ""
        for _ in range(12):
            q = h[-1].unsqueeze(1).expand(-1, enc.size(1), -1)
            w = self.v(torch.tanh(self.W(torch.cat([q, enc], 2)))).squeeze(2).softmax(1)
            x = torch.cat([self.tgt_emb(prev).unsqueeze(1), torch.bmm(w.unsqueeze(1), enc)], 2)
            o, h = self.decoder(x, h)
            prev = self.out(o.squeeze(1)).argmax(1)
            if prev.item() == 2: break
            out += "0123456789-"[prev.item() - 4] if prev.item() >= 4 else ""
        return out


@st.cache_resource(show_spinner="Training the models on the BBC articles (first start only)...")
def load_everything():
    for name, path in [("punkt_tab", "tokenizers/punkt_tab"), ("stopwords", "corpora/stopwords")]:
        try: nltk.data.find(path)
        except LookupError: nltk.download(name, quiet=True)
    if not os.path.exists("data/bbc_news.csv"): download_data()
    df = pd.read_csv("data/bbc_news.csv").fillna("").drop_duplicates(subset=["lead", "body"]).reset_index(drop=True)
    df["text"] = df["title"] + ". " + df["lead"] + " " + df["body"]
    m = {"df": df, "stop": set(stopwords.words("english"))}
    m["clf"] = Pipeline([("tfidf", TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)),
                         ("lr", LogisticRegression(max_iter=1000, C=5))]).fit(df["text"], df["category"])
    # spelling vocabulary and bigram counts
    m["freq"] = {w: c for w, c in Counter(re.findall(r"[a-z]+", " ".join(df["text"]).lower())).items() if c >= 5}
    m["bigrams"] = defaultdict(Counter)
    for lead in df["lead"]:
        w = [x for x in word_tokenize(lead.lower()) if x.isalnum()]
        for a, b in zip(w, w[1:]): m["bigrams"][a][b] += 1
    # passages for question answering
    m["passages"], m["owner"] = [], []
    for i in range(len(df)):
        buf = []
        for s in sent_tokenize(df["lead"][i] + " " + df["body"][i]) + [None]:
            if s: buf += s.split()
            if len(buf) >= 80 or (s is None and len(buf) >= 15):
                m["passages"].append(" ".join(buf)); m["owner"].append(i); buf = []
    m["rag"] = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(m["passages"])
    m["P"] = m["rag"].transform(m["passages"])
    # entity recognition with our extra product rules
    m["nlp"] = spacy.load("en_core_web_sm")
    m["nlp"].add_pipe("entity_ruler", before="ner").add_patterns([{"label": "PRODUCT", "pattern": p} for p in
        ["iPod", "iPods", "PlayStation 3", "PlayStation 2", "Xbox", "Firefox", "Internet Explorer", "Windows XP"]])
    saved = torch.load("models/date_model.pt", map_location="cpu")
    m["src_id"], m["date"] = saved["src_id"], DateModel(len(saved["src_id"]) + 4)
    m["date"].load_state_dict(saved["state"]); m["date"].eval()
    return m


M = load_everything()


def correct_word(w):
    if w in M["freq"] or not w.isalpha() or len(w) < 4: return w
    near = [(nltk.edit_distance(w, v), -c, v) for v, c in M["freq"].items() if abs(len(v) - len(w)) <= 2]
    d, _, best = min(near) if near else (9, 0, w)
    return best if d <= 2 else w

def summarize(text, n=2):
    sents = [s for s in sent_tokenize(text) if len(s.split()) >= 6]
    if len(sents) <= n: return " ".join(sents)
    S = M["clf"].named_steps["tfidf"].transform(sents)
    score = S @ np.asarray(S.mean(axis=0)).ravel()
    return " ".join(sents[i] for i in sorted(np.argsort(-score)[:n]))

def read_upload(f):
    if f.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(f).pages)
    if f.name.lower().endswith(".docx"):
        import docx
        return "\n".join(p.text for p in docx.Document(f).paragraphs)
    return f.read().decode("utf-8", errors="replace")

def read_url(url):
    import requests
    page = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    page.raise_for_status()
    return " ".join(p.get_text(" ", strip=True) for p in BeautifulSoup(page.text, "html.parser").find_all("p"))


st.title("📰 Smart News Analyzer")
st.caption("AIC365 Natural Language Processing · Faraz Ali (FA23-BDS-049) · Saad Ahmad (FA23-BDS-060)")
tab0, tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔍 Analyze an article", "💬 Ask the news", "⌨️ Typing helper"])

with tab0:
    R, df = json.load(open("models/results.json")), M["df"]
    scores = pd.DataFrame(R["classifiers"]).T.sort_values("accuracy", ascending=False)
    k = st.columns(5)
    k[0].metric("Articles", f"{len(df):,}"); k[1].metric("Categories", df["category"].nunique())
    k[2].metric("Best accuracy", f"{scores['accuracy'].iloc[0]:.1%}", help=scores.index[0])
    k[3].metric("LDA topic match", "86.6%", help="Articles whose LDA topic matches their real category (8 topics)")
    k[4].metric("Date model", "100%", help="Exact matches on 800 test dates, with attention")
    a, b = st.columns([3, 2])
    with a, st.container(border=True):
        st.subheader("Model comparison"); st.caption(f"Accuracy on 314 test articles. Best: {scores.index[0]}")
        st.bar_chart((scores["accuracy"] * 100).round(1).rename(lambda n: n.replace("Logistic Regression", "LogReg")).rename("Accuracy (%)"), horizontal=True, sort="-Accuracy (%)", height=300, x_label="", y_label="")
    with b, st.container(border=True):
        st.subheader("Articles per category"); st.caption("BBC News, 2004-2005, after removing duplicates")
        st.bar_chart(df["category"].value_counts().rename("Articles"), height=300, x_label="", y_label="Articles")
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.subheader("Words that decide a category", help="Highest Logistic Regression weights")
        cat = st.selectbox("Category", list(M["clf"].classes_), key="dash_cat")
        w = M["clf"].named_steps["lr"].coef_[list(M["clf"].classes_).index(cat)]; names = M["clf"].named_steps["tfidf"].get_feature_names_out()
        top = w.argsort()[::-1][:10]
        st.bar_chart(pd.Series(w[top], index=names[top], name="Weight"), horizontal=True, sort="-Weight", height=310, x_label="", y_label="")
    with b, st.container(border=True):
        st.subheader("Smoothing methods"); st.caption("Perplexity: lower is better. Without smoothing it is infinite.")
        p = pd.Series({n.replace("(trigram)", "tri"): v for n, v in R["perplexity"].items() if v != "inf"}, name="Perplexity").round(1)
        st.bar_chart(p, horizontal=True, sort="Perplexity", height=375, x_label="", y_label="")
    st.subheader("Charts from the notebook")
    charts = {"Attention heatmap": ("attention", "Which input characters the model looks at while writing each part of the date."),
              "Confusion matrix": ("confusion", "Actual against predicted category for Naive Bayes and Logistic Regression."),
              "RNN, LSTM, GRU training": ("rnn_curves", "Training loss and validation accuracy for 10 epochs."),
              "Word vectors (PCA)": ("pca", "GloVe vectors in 2D. Words of the same subject sit together."),
              "Choosing LDA topics": ("coherence", "Coherence is highest at 8 topics.")}
    pick = st.segmented_control("Chart", list(charts), default="Attention heatmap", label_visibility="collapsed") or "Attention heatmap"
    st.image(f"figures/{charts[pick][0]}.png", caption=charts[pick][1], width=900)


with tab1:
    source = st.radio("Where is the article?", ["Example", "Paste text", "Upload a file", "Web link"], horizontal=True)
    text = ""
    if source == "Example":
        c = st.selectbox("Category", sorted(M["df"]["category"].unique()))
        sub = M["df"][M["df"]["category"] == c].head(30)
        text = M["df"].loc[st.selectbox("Article", sub.index, format_func=lambda i: M["df"]["title"][i]), "text"]
    elif source == "Paste text":
        text = st.text_area("Article text", height=220)
    elif source == "Upload a file":
        f = st.file_uploader("PDF, Word or text file", type=["pdf", "docx", "txt"])
        if f:
            text = read_upload(f)
            if not text.strip(): st.warning("No text found in this file. It may be a scanned image.")
    else:
        url = st.text_input("Link", placeholder="https://...")
        if url:
            try: text = read_url(url)
            except Exception as e: st.error(f"Could not open this link: {e}")

    if text.strip():
        doc = M["nlp"](text)
        p = M["clf"].predict_proba([text])[0]; classes = M["clf"].classes_
        a, b, c = st.columns(3)
        a.metric("Category", classes[p.argmax()].title(), f"{p.max():.0%} confident", delta_color="off")
        b.metric("Words", sum(t.is_alpha for t in doc)); c.metric("Sentences", len(sent_tokenize(text)))
        st.subheader("Summary"); st.write(summarize(text))
        left, right = st.columns(2)
        with left:
            st.subheader("Key facts")
            for name, pat in PATTERNS.items():
                found = list(dict.fromkeys(x.strip() for x in re.findall(pat, text)))
                if name == "Dates":
                    found = [f"{x} → {M['date'].translate([M['src_id'].get(ch, 3) for ch in x.lower()])}" if re.search(r"\d{4}$", x) else x for x in found]
                st.write(f"**{name}:**", ", ".join(x.replace("$", "\\$") for x in found) or "none")
            words = Counter(t.lemma_.lower() for t in doc if t.pos_ in ("NOUN", "PROPN") and t.is_alpha and len(t) > 2 and t.text.lower() not in M["stop"])
            st.write("**Keywords:**", ", ".join(w for w, _ in words.most_common(8)))
        with right:
            st.subheader("Category scores")
            st.bar_chart(pd.Series(p, index=classes, name="probability"), horizontal=True, height=230)
        st.subheader("Names, places and organisations")
        html = displacy.render(doc, style="ent", options={"ents": ["PERSON", "ORG", "GPE", "PRODUCT", "MONEY", "DATE"]})
        st.markdown(f"<div style='background:#fff;color:#111;padding:14px;border-radius:8px'>{html}</div>".replace("\n", " "), unsafe_allow_html=True)

with tab2:
    st.write("Ask about news from 2004-2005. If nothing matches well enough, the system says so instead of guessing.")
    q = st.text_input("Question", "When will Tony Blair hold the general electon?")
    if q.strip():
        fixed = " ".join(correct_word(w) for w in re.findall(r"[\w'-]+", q.lower()))
        if fixed != " ".join(re.findall(r"[\w'-]+", q.lower())): st.info(f"Searching for: {fixed}")
        S = (M["rag"].transform([fixed]) @ M["P"].T).toarray()[0]; best = int(S.argmax())
        if S[best] < RAG_THRESHOLD:
            st.warning(f"Not found in our news collection (best match {S[best]:.2f}, needed {RAG_THRESHOLD}).")
        else:
            sents = sent_tokenize(M["passages"][best])
            st.success(sents[int((M["rag"].transform([fixed]) @ M["rag"].transform(sents).T).toarray()[0].argmax())].replace("$", "\\$"))
            st.caption(f"Source: {M['df']['title'][M['owner'][best]]} · match score {S[best]:.2f}")
            with st.expander("Show the passage"): st.write(M["passages"][best].replace("$", "\\$"))

with tab3:
    t = st.text_input("Start typing a sentence", "the prime")
    if t.strip():
        words = re.findall(r"[a-z0-9]+", t.lower())
        wrong = {w: correct_word(w) for w in words if correct_word(w) != w}
        if wrong: st.write("**Spelling:**", ", ".join(f"{a} → {b}" for a, b in wrong.items()))
        options = M["bigrams"][correct_word(words[-1])].most_common(4) if words else []
        st.write("**Next word:**", ", ".join(f"{w} ({c})" for w, c in options) or "no suggestion")
        st.caption("The number shows how many times this word pair appears in the articles (bigram count).")
