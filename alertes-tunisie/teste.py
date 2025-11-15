import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from datetime import datetime
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

# Session requests avec retries et User-Agent
session = requests.Session()
retry_strategy = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("http://", adapter)
session.mount("https://", adapter)
session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
})

def extraire_date_contenu(url, soup=None):
    try:
        # Try to extract date from search page soup
        if soup:
            date_tag = soup.find("span", class_="bdayh-date")
            if date_tag:
                return date_tag.get_text(strip=True)

        # Fetch article page if no soup provided or no date found
        response = session.get(url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Try <span class="bdayh-date"> on article page
        date_tag = soup.find("span", class_="bdayh-date")
        if date_tag:
            return date_tag.get_text(strip=True)

        # Try meta tag
        meta_date = soup.find("meta", property="article:published_time")
        if meta_date and meta_date.get("content"):
            try:
                return datetime.strptime(meta_date["content"], "%Y-%m-%dT%H:%M:%S%z").strftime("%d %B %Y")
            except ValueError:
                pass

        # Fallback: Extract from URL
        url_match = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url)
        if url_match:
            try:
                return datetime.strptime(f"{url_match.group(3)}/{url_match.group(2)}/{url_match.group(1)}", "%d/%m/%Y").strftime("%d %B %Y")
            except ValueError:
                pass

        return None
    except Exception as e:
        print(f"Erreur pour {url} : {e}")
        return None

def scrape_lapresse_articles(pages=2):
    articles = []
    base_url = "https://lapresse.tn"
    seen_urls = set()  # To avoid duplicates
    seen_titles = set()  # To avoid duplicate titles
    relevant_keywords = ["eau", "coupure", "sonede", "potable", "perturbation", "panne"]  # Include "panne"

    try:
        for i in range(1, pages + 1):
            url = f"{base_url}/page/{i}/?s=coupure+d+eau"
            print(f"Scraping page {i}: {url}")
            response = session.get(url, timeout=30)
            response.raise_for_status()
            print(f"HTTP Status: {response.status_code}")
            
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Find articles
            article_elements = soup.find_all("article")
            print(f"Found {len(article_elements)} articles with tag 'article' on page {i}")

            for article in article_elements:
                # Extract link and title
                titre_tag = article.find("h2", class_="entry-title")
                a_tag = titre_tag.find("a", href=True) if titre_tag else None
                
                if not (a_tag and titre_tag):
                    print("Skipping article: Missing link or title")
                    continue

                lien = a_tag["href"]
                if not lien.startswith("http"):
                    lien = base_url + lien
                
                # Skip duplicates by URL
                if lien in seen_urls:
                    print(f"Skipping duplicate article (URL): {lien}")
                    continue
                seen_urls.add(lien)

                titre = titre_tag.get_text(strip=True)

                # Skip duplicates by title
                if titre in seen_titles:
                    print(f"Skipping duplicate article (title): {titre}")
                    continue
                seen_titles.add(titre)

                # Filter out non-relevant articles
                if not any(keyword in titre.lower() for keyword in relevant_keywords):
                    print(f"Skipping non-relevant article: {titre}")
                    continue

                # Extract summary
                resume_tag = article.find("p", class_="block-exb")
                resume = resume_tag.get_text(strip=True)[:300] + "..." if resume_tag else None

                # Extract category
                categorie_tag = article.find("a", rel="category tag")
                categorie = categorie_tag.get_text(strip=True) if categorie_tag else None

                # Extract date from search page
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

        print(f"LaPresse.tn: {len(articles)} articles scrapés (après filtrage et déduplication).")
    except Exception as e:
        print(f"Erreur scraping LaPresse.tn: {e}")
    finally:
        session.close()
    
    return pd.DataFrame(articles)

# Tester la fonction
if __name__ == "__main__":
    df = scrape_lapresse_articles(pages=2)
    print("\nRésultats du scraping :")
    print(df[['titre', 'resume', 'categorie', 'date_contenu', 'lien']])
    df.to_csv("lapresse_articles.csv", index=False, encoding="utf-8")
    print("\nLes résultats ont été sauvegardés dans 'lapresse_articles.csv'.")