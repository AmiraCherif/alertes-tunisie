import os
import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from datetime import datetime
from flask import Flask, render_template_string, jsonify, request
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from apscheduler.schedulers.background import BackgroundScheduler
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import unicodedata

app = Flask(__name__)

# Configuration (token HF)
HF_TOKEN = os.getenv("HF_TOKEN")

#os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_toke"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Variable globale pour vectorstore
vectorstore = None
embeddings = None

# Session requests avec retries et User-Agent
session = requests.Session()
retry_strategy = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("http://", adapter)
session.mount("https://", adapter)
session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
})

# Fonctions utilitaires
def normalize_title(titre):
    titre_norm = unicodedata.normalize('NFD', titre.lower())
    titre_norm = ''.join(c for c in titre_norm if unicodedata.category(c) != 'Mn')
    return re.sub(r'\s+', ' ', titre_norm.strip())

def parse_date(date_str):
    """Convertir une date string en objet datetime."""
    try:
        # Liste des mois en français
        month_map = {
            'janvier': 1, 'février': 2, 'mars': 3, 'avril': 4, 'mai': 5, 'juin': 6,
            'juillet': 7, 'août': 8, 'septembre': 9, 'octobre': 10, 'novembre': 11, 'décembre': 12
        }
        # Exemple: "20 octobre 2025" -> datetime(2025, 10, 20)
        day, month_str, year = date_str.split()
        month = month_map[month_str.lower()]
        return datetime(int(year), month, int(day))
    except (ValueError, KeyError):
        return None

def extraire_date_contenu(url, soup=None):
    try:
        if soup:
            date_tag = soup.find("span", class_="bdayh-date")
            if date_tag:
                return date_tag.get_text(strip=True)

        response = session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Regex pour date en français
        match = re.search(r"\b(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+(\d{4})\b", soup.get_text(separator=' ', strip=True), re.IGNORECASE)
        if match:
            return f"{match.group(1)} {match.group(2)} {match.group(3)}"
        
        # Fallback URL
        url_match = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url)
        if url_match:
            month_names = {1: 'janvier', 2: 'février', 3: 'mars', 4: 'avril', 5: 'mai', 6: 'juin',
                           7: 'juillet', 8: 'août', 9: 'septembre', 10: 'octobre', 11: 'novembre', 12: 'décembre'}
            month = int(url_match.group(2))
            return f"{url_match.group(3)} {month_names[month]} {url_match.group(1)}"
        return None
    except Exception as e:
        print(f"Erreur pour {url} : {e}")
        return None

# Fonctions de scraping
def scrape_tunisienumerique_articles(pages=3):
    articles = []
    base_url = "https://www.tunisienumerique.com"
    seen_urls = set()
    seen_titles = set()
    relevant_keywords = ["eau", "coupure", "sonede", "potable", "perturbation", "panne", "électricité", "steg"]
    try:
        for i in range(1, pages + 1):
            url = f"{base_url}/page/{i}/?s=coupure+electricit%C3%A9++ET+EAU"
            response = session.get(url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            for li in soup.find_all("li", class_="infinite-post"):
                a_tag = li.find("a", href=True)
                titre_tag = li.find("h2")
                resume_tag = li.find("p")
                categorie_tag = li.find("span", class_="side-list-cat")

                if a_tag and titre_tag:
                    lien = a_tag["href"]
                    if lien in seen_urls:
                        continue
                    seen_urls.add(lien)

                    titre = titre_tag.text.strip()
                    titre_normalized = normalize_title(titre)
                    if titre_normalized in seen_titles:
                        continue
                    seen_titles.add(titre_normalized)

                    if not any(keyword in titre.lower() for keyword in relevant_keywords):
                        continue

                    resume = resume_tag.text.strip()[:300] + "..." if resume_tag else None
                    categorie = categorie_tag.text.strip() if categorie_tag else None
                    date_contenu = extraire_date_contenu(lien)
                    date_meta = date_contenu

                    articles.append({
                        "source": "tunisienumerique",
                        "titre": titre,
                        "resume": resume,
                        "categorie": categorie,
                        "date_meta": date_meta,
                        "date_contenu": date_contenu,
                        "lien": lien
                    })
        print(f"Tunisienumerique: {len(articles)} articles scrapés.")
    except Exception as e:
        print(f"Erreur scraping Tunisienumerique: {e}")
    return pd.DataFrame(articles)

def scrape_kapitalis_articles(pages=3):
    articles = []
    seen_urls = set()
    seen_titles = set()
    relevant_keywords = ["eau", "coupure", "sonede", "potable", "perturbation", "panne", "électricité", "steg"]
    try:
        for i in range(1, pages + 1):
            url = f"https://kapitalis.com/tunisie/page/{i}/?s=electricit%C3%A9+eau"
            response = session.get(url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            for article in soup.find_all("article", class_="cmsmasters_archive_type"):
                titre_tag = article.find("h2", class_="cmsmasters_archive_item_title")
                lien_tag = titre_tag.find("a") if titre_tag else None
                resume_tag = article.find("div", class_="cmsmasters_archive_item_content")
                date_tag = article.find("abbr", class_="published")
                categorie_tags = article.find_all("a", rel="category tag")

                titre = titre_tag.text.strip() if titre_tag else None
                lien = lien_tag["href"] if lien_tag else None
                if not (titre and lien):
                    continue
                if lien in seen_urls:
                    continue
                seen_urls.add(lien)

                titre_normalized = normalize_title(titre)
                if titre_normalized in seen_titles:
                    continue
                seen_titles.add(titre_normalized)

                if not any(keyword in titre.lower() for keyword in relevant_keywords):
                    continue

                resume = resume_tag.text.strip()[:300] + "..." if resume_tag else None
                date = date_tag.text.strip() if date_tag else None
                categories = [cat.text.strip() for cat in categorie_tags]
                date_contenu = extraire_date_contenu(lien)

                articles.append({
                    "source": "kapitalis",
                    "titre": titre,
                    "resume": resume,
                    "date_meta": date,
                    "date_contenu": date_contenu,
                    "categorie": categories[0] if categories else None,
                    "lien": lien
                })
        print(f"Kapitalis: {len(articles)} articles scrapés.")
    except Exception as e:
        print(f"Erreur scraping Kapitalis: {e}")
    return pd.DataFrame(articles)

def scrape_letemps_articles(pages=3):
    articles = []
    seen_urls = set()
    seen_titles = set()
    relevant_keywords = ["eau", "coupure", "sonede", "potable", "perturbation", "panne", "électricité", "steg"]

    try:
        for i in range(1, pages + 1):
            url = f"https://letemps.news/page/{i}/?s=electricite+eau"
            print(f"Scraping letemps page {i}: {url}")
            response = session.get(url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            for article in soup.find_all("article", class_="l-post"):
                titre_tag = article.find("h2", class_="is-title")
                lien_tag = titre_tag.find("a") if titre_tag else None
                resume_tag = article.find("div", class_="excerpt")

                if titre_tag and lien_tag:
                    lien = lien_tag["href"]
                    if not lien.startswith("http"):
                        lien = "https://letemps.news" + lien
                    if lien in seen_urls:
                        continue
                    seen_urls.add(lien)

                    titre = titre_tag.text.strip()
                    titre_normalized = normalize_title(titre)
                    if titre_normalized in seen_titles:
                        continue
                    seen_titles.add(titre_normalized)

                    if not any(keyword in titre.lower() for keyword in relevant_keywords):
                        continue

                    resume = resume_tag.text.strip()[:300] + "..." if resume_tag else ""

                    # Date extraction spécifique à letemps : prioriser URL
                    date_contenu = extract_date_from_url(lien)  # Nouvelle fonction
                    if not date_contenu:
                        date_contenu = extraire_date_contenu(lien)  # Fallback

                    print(f"Debug letemps - Titre: {titre[:50]}... - Date: {date_contenu} - Lien: {lien}")

                    articles.append({
                        "source": "letemps",
                        "titre": titre,
                        "resume": resume,
                        "date_meta": date_contenu,
                        "date_contenu": date_contenu,
                        "lien": lien
                    })
        print(f"Letemps: {len(articles)} articles scrapés.")
    except Exception as e:
        print(f"Erreur scraping Letemps: {e}")
    return pd.DataFrame(articles)

# Nouvelle fonction pour extraire date depuis URL (robuste pour letemps)
def extract_date_from_url(url):
    url_match = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url)
    if url_match:
        month_names = {1: 'janvier', 2: 'février', 3: 'mars', 4: 'avril', 5: 'mai', 6: 'juin',
                       7: 'juillet', 8: 'août', 9: 'septembre', 10: 'octobre', 11: 'novembre', 12: 'décembre'}
        month = int(url_match.group(2))
        day = url_match.group(3)
        year = url_match.group(1)
        return f"{day} {month_names[month]} {year}"
    return None

def scrape_lapresse_articles(pages=3):
    articles = []
    base_url = "https://lapresse.tn"
    seen_urls = set()
    seen_titles = set()
    relevant_keywords = ["eau", "coupure", "sonede", "potable", "perturbation", "panne"]

    try:
        for i in range(1, pages + 1):
            url = f"{base_url}/page/{i}/?s=coupure+d+eau"
            print(f"Scraping page {i}: {url}")
            response = session.get(url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            article_elements = soup.find_all("article")
            print(f"Found {len(article_elements)} articles on page {i}")

            for article in article_elements:
                titre_tag = article.find("h2", class_="entry-title")
                a_tag = titre_tag.find("a", href=True) if titre_tag else None
                
                if not (a_tag and titre_tag):
                    continue

                lien = a_tag["href"]
                if not lien.startswith("http"):
                    lien = base_url + lien
                
                if lien in seen_urls:
                    continue
                seen_urls.add(lien)

                titre = titre_tag.get_text(strip=True)
                titre_normalized = normalize_title(titre)
                
                if titre_normalized in seen_titles:
                    continue
                seen_titles.add(titre_normalized)

                if not any(keyword in titre.lower() for keyword in relevant_keywords):
                    continue

                resume_tag = article.find("p", class_="block-exb")
                resume = resume_tag.get_text(strip=True)[:300] + "..." if resume_tag else None

                categorie_tag = article.find("a", rel="category tag")
                categorie = categorie_tag.get_text(strip=True) if categorie_tag else None

                date_contenu = extraire_date_contenu(lien, article)
                date_meta = date_contenu

                articles.append({
                    "source": "lapresse",
                    "titre": titre,
                    "resume": resume,
                    "categorie": categorie,
                    "date_meta": date_meta,
                    "date_contenu": date_contenu,
                    "lien": lien
                })
                print(f"Added article: {titre}")

        print(f"LaPresse.tn: {len(articles)} articles scrapés.")
    except Exception as e:
        print(f"Erreur scraping LaPresse.tn: {e}")
    finally:
        session.close()
    
    return pd.DataFrame(articles)

# Mise à jour CSV et vectorstore
def update_data():
    global vectorstore, embeddings
    print("Scraping planifié en cours...")
    df1 = scrape_tunisienumerique_articles(pages=3)
    df2 = scrape_kapitalis_articles(pages=3)
    df3 = scrape_letemps_articles(pages=3)
    df4 = scrape_lapresse_articles(pages=3)

    # Harmoniser les colonnes
    dfs = [df1, df2, df3, df4]
    valid_dfs = []
    for i, df in enumerate(dfs, 1):
        if df is None or not isinstance(df, pd.DataFrame):
            print(f"Avertissement : DataFrame vide pour source {i}. Création DataFrame vide.")
            df = pd.DataFrame(columns=["source", "titre", "resume", "date_meta", "date_contenu", "lien"])
        if 'categories' in df.columns:
            df.drop(columns=['categories'], inplace=True)
        if 'categorie' in df.columns:
            df.drop(columns=['categorie'], inplace=True)
        valid_dfs.append(df)
    
    df_combined = pd.concat(valid_dfs, ignore_index=True)
    
    # Supprimer les doublons basés sur le lien et le titre normalisé
    df_combined['titre_normalized'] = df_combined['titre'].apply(normalize_title)
    df_combined = df_combined.drop_duplicates(subset=['lien', 'titre_normalized'], keep='first')
    
    # Filtrer les articles non pertinents
    relevant_keywords = ["eau", "coupure", "sonede", "potable", "perturbation", "panne", "électricité", "steg"]
    df_combined = df_combined[df_combined['titre'].str.lower().str.contains('|'.join(relevant_keywords), na=False)]
    
    # Convertir date_contenu en datetime pour tri
    df_combined['date_contenu_dt'] = df_combined['date_contenu'].apply(parse_date)
    df_combined = df_combined.sort_values(by='date_contenu_dt', ascending=False)
    
    df_combined.to_csv("articles_combines.csv", index=False, encoding="utf-8")
    print(f"CSV mis à jour: {len(df_combined)} articles.")
    
    # Recharger vectorstore
    try:
        loader = CSVLoader(file_path="articles_combines.csv", source_column="lien")
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        if chunks:
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/multi-qa-mpnet-base-dot-v1")
            vectorstore = FAISS.from_documents(chunks, embeddings)
            vectorstore.save_local("faiss_index")
            print("Vectorstore mis à jour.")
    except Exception as e:
        print(f"Erreur vectorstore: {e}.")

# Prompt templates et génération d'alertes
prompt_templates = {
    'electricity': ChatPromptTemplate.from_messages([
        ("system", "Tu es un expert en alertes pour coupures d'électricité en Tunisie. Priorise les articles les plus récents (basés sur date_contenu)."),
        ("human", "Contexte: {context}\n\nQuestion: {question}\n\nRéponse: Alerte claire en français (dates, lieux, causes, sources). Indique uniquement la perturbation la plus récente.")
    ]),
    'water': ChatPromptTemplate.from_messages([
        ("system", "Tu es un expert en alertes pour coupures d'eau en Tunisie. Priorise les articles les plus récents (basés sur date_contenu)."),
        ("human", "Contexte: {context}\n\nQuestion: {question}\n\nRéponse: Alerte claire en français (dates, lieux, impacts, sources). Indique uniquement la perturbation la plus récente.")
    ]),
    'other': ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant utile pour alertes générales sur perturbations en Tunisie. Priorise les articles les plus récents (basés sur date_contenu)."),
        ("human", "Contexte: {context}\n\nQuestion: {question}\n\nRéponse: Alerte claire en français (dates, lieux, sources). Indique uniquement la perturbation la plus récente.")
    ])
}

def generate_alerte(question="Quelle est la perturbation la plus récente en Tunisie et où a-t-elle eu lieu ?"):
    global vectorstore, embeddings
    if vectorstore is None or os.path.getmtime("articles_combines.csv") > os.path.getmtime("faiss_index/index.faiss"):
        print("Mise à jour du vectorstore car CSV modifié...")
        update_data()
    
    # Charger le CSV pour trier par date
    df = pd.read_csv("articles_combines.csv")
    df['date_contenu_dt'] = df['date_contenu'].apply(parse_date)
    df = df.sort_values(by='date_contenu_dt', ascending=False)
    
    # Filtrer les articles pertinents
    relevant_keywords = ["eau", "coupure", "sonede", "potable", "perturbation", "panne", "électricité", "steg"]
    df = df[df['titre'].str.lower().str.contains('|'.join(relevant_keywords), na=False)]
    
    # Sélectionner l'article le plus récent
    if not df.empty:
        most_recent = df.iloc[0]
        context = f"{most_recent['titre']} - {most_recent['resume']} - Source: {most_recent['source']} - Date: {most_recent['date_contenu']} - Lien: {most_recent['lien']}"
    else:
        context = "Aucune perturbation récente trouvée."
    
    endpoint = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        temperature=0.1,
        max_new_tokens=200,
    )
    llm = ChatHuggingFace(llm=endpoint)
    
    selected_prompt = prompt_templates['other']
    if "eau" in question.lower():
        selected_prompt = prompt_templates['water']
    elif "électricité" in question.lower():
        selected_prompt = prompt_templates['electricity']
    
    rag_chain = (
        {"context": lambda x: context, "question": RunnablePassthrough()}
        | selected_prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain.invoke(question)

@app.route('/')
def index():
    question = request.args.get('q', "Quelle est la perturbation la plus récente en Tunisie et où a-t-elle eu lieu ?")
    alerte = generate_alerte(question)
    
    html_template = """
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <title>Alertes Perturbations Tunisie</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background-color: #f4f4f4; }
            .container { max-width: 800px; margin: auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
            .alerte { background: #ffeb3b; padding: 15px; border-left: 5px solid #f57c00; margin: 10px 0; }
            .form { margin: 20px 0; }
            input[type="text"] { width: 60%; padding: 10px; }
            button { padding: 10px 20px; background: #2196f3; color: white; border: none; cursor: pointer; margin: 0 5px; }
            button:hover { background: #1976d2; }
            .test-btn { background: #4caf50; }
            .test-btn:hover { background: #388e3c; }
            .scheduler-info { background: #f0f8ff; padding: 10px; margin: 10px 0; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔔 Agent de Surveillance des Services Publics - Tunisie</h1>
            <p><em>Dernière mise à jour: {{ last_update }}</em></p>
            <div class="scheduler-info">
                <p>Scraping automatique programmé toutes les 30 minutes.</p>
                <a href="/test_manual"><button class="test-btn">🔄 Test Manuel (Scraping + Génération Alerte)</button></a>
            </div>
            <form class="form" method="GET">
                <input type="text" name="q" value="{{ question }}" placeholder="Ex: Coupures d'eau à Tunis ?">
                <button type="submit">Générer Alerte</button>
            </form>
            <div class="alerte">
                <h2>🚨 Alerte Générée</h2>
                <p>{{ alerte }}</p>
            </div>
            <h3>Sources Récentes (CSV)</h3>
            <ul>
                {% for item in recent_articles %}
                <li><strong>{{ item.titre }}</strong> - {{ item.date_contenu }} - <a href="{{ item.lien }}" target="_blank">{{ item.source }}</a></li>
                {% endfor %}
            </ul>
            <a href="/update"><button>Actualiser Données Seulement</button></a>
        </div>
    </body>
    </html>
    """
    
    if os.path.exists("articles_combines.csv"):
        df = pd.read_csv("articles_combines.csv")
        df['date_contenu_dt'] = df['date_contenu'].apply(parse_date)
        df = df.sort_values(by='date_contenu_dt', ascending=False)
        recent_articles = df.head(5).to_dict('records')
    else:
        recent_articles = []
    
    last_update = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    
    return render_template_string(html_template, 
                                 alerte=alerte, 
                                 question=question, 
                                 last_update=last_update, 
                                 recent_articles=recent_articles)

@app.route('/test_manual')
def test_manual():
    update_data()
    test_question = "Quelle est la perturbation la plus récente en Tunisie ?"
    test_alerte = generate_alerte(test_question)
    return jsonify({
        "message": "Test manuel exécuté !",
        "scraping": "Mis à jour",
        "alerte_test": test_alerte,
        "question_test": test_question
    })

@app.route('/update')
def update_data_route():
    update_data()
    return jsonify({"message": "Données mises à jour ! Rafraîchissez la page principale."})

if __name__ == '__main__':
    print("Vérification faiss_index existant...")
    if os.path.exists("faiss_index") and os.path.exists("faiss_index/index.faiss"):
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/multi-qa-mpnet-base-dot-v1")
        vectorstore = FAISS.load_local("faiss_index", embeddings=embeddings, allow_dangerous_deserialization=True)
        print("✅ App démarrée avec faiss_index existant.")
    else:
        print("faiss_index non trouvé. Lancement scraping initial...")
        update_data()
    
    scheduler = BackgroundScheduler()
    scheduler.add_job(func=update_data, trigger="interval", seconds=1800)
    scheduler.start()
    print("Scheduler démarré : scraping toutes les 30 minutes.")
    
    app.run(debug=True, host='127.0.0.1', port=5000)