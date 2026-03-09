You are a senior data engineer, AI engineer, and analytics platform architect.

Your task is to design and implement an enterprise-grade analytics platform called:

Global Innovation & Funding Intelligence Platform

This platform will collect, process, and analyze global innovation funding opportunities, startup investment trends, and technology sector growth insights. The system will help business development teams identify funding opportunities, strategic partnerships, and emerging markets.

The platform must use professional software engineering practices and a scalable modular architecture.

---

PROJECT GOALS

The platform must:

1. Collect global funding opportunities from multiple public sources.
2. Scrape grant and innovation program websites.
3. Store structured data in a centralized database.
4. Use AI/NLP to analyze funding descriptions and categorize sectors.
5. Identify emerging technology sectors and investment trends.
6. Provide strategic insights for business development teams.
7. Deliver a professional analytics dashboard for decision-makers.

---

TECHNOLOGY STACK

Programming Language:
Python

Core Libraries:

pandas
numpy
sqlalchemy
requests
beautifulsoup4
plotly
streamlit
scikit-learn
nltk or spaCy

Optional AI libraries:

sentence-transformers
transformers

Database:

PostgreSQL-ready schema
SQLite for local development

---

PROJECT STRUCTURE

Create the following enterprise-grade structure:

innovation-intelligence-platform/

data/
raw/
processed/

src/

```
ingestion/
    web_scrapers/
    api_collectors/

processing/
    data_cleaning/
    data_transformation/

database/
    models/
    repositories/

ai_analysis/
    text_processing/
    sector_classification/
    trend_detection/

analytics/
    market_analysis/
    funding_analysis/

visualization/
```

dashboard/

notebooks/

tests/

docs/

requirements.txt
README.md

---

STEP 1 – ENVIRONMENT SETUP

Create a Python environment.

Install dependencies:

pandas
numpy
sqlalchemy
requests
beautifulsoup4
plotly
streamlit
scikit-learn
nltk
sentence-transformers

Create requirements.txt listing all dependencies.

---

STEP 2 – WEB SCRAPING MODULE

Build a scraping engine that collects funding and grant opportunities from innovation and research websites.

Example sources include:

innovation grant portals
research funding portals
startup funding databases
international development funding websites

The scraper must:

extract program name
extract funding amount
extract sector or category
extract eligibility information
extract country or region
extract application deadlines
extract program description

Technical requirements:

use requests for HTTP
use BeautifulSoup for HTML parsing
implement pagination support
handle missing fields
log scraping activity

Functions to implement:

scrape_funding_programs()
extract_program_data()
parse_funding_amount()
clean_scraped_data()

Store raw results into:

data/raw/

---

STEP 3 – DATA CLEANING AND TRANSFORMATION

Transform scraped and imported datasets into clean structured data.

Tasks include:

remove duplicates
normalize sector names
convert currencies
extract year fields
normalize country names
validate numeric values

Functions:

clean_dataset()
normalize_sectors()
standardize_currency()
extract_dates()

Save processed data into:

data/processed/

---

STEP 4 – DATABASE LAYER

Design a structured relational schema.

Tables:

funding_programs
organizations
countries
sectors
investments
applications

Use SQLAlchemy ORM.

Functions:

initialize_database()
create_tables()
insert_records()
query_funding_data()

Ensure schema supports PostgreSQL deployment.

---

STEP 5 – AI / NLP ANALYSIS

Build an AI module that analyzes funding program descriptions to detect technology sectors.

Use NLP techniques to classify funding opportunities into sectors such as:

Artificial Intelligence
Renewable Energy
HealthTech
AgriTech
FinTech
Cybersecurity
Biotechnology

Processing pipeline:

clean text
tokenize descriptions
extract keywords
vectorize text
classify sectors

Use:

scikit-learn or sentence-transformers

Functions:

clean_text()
extract_keywords()
classify_sector()
detect_emerging_sectors()

Output AI insights for analytics modules.

---

STEP 6 – MARKET INTELLIGENCE ANALYTICS

Create analytics modules to generate strategic insights.

Required analyses:

funding distribution by sector
top funding programs globally
investment trends by year
emerging technology sectors
regional funding distribution

Functions:

analyze_sector_funding()
analyze_global_trends()
identify_top_opportunities()
calculate_sector_growth()

Return structured pandas DataFrames.

---

STEP 7 – DATA VISUALIZATION

Create interactive charts using Plotly.

Charts include:

sector funding distribution
yearly funding trends
top funding programs
global funding heatmap

Functions:

plot_sector_funding()
plot_trend_analysis()
plot_top_programs()
plot_geographic_distribution()

Charts must be interactive.

---

STEP 8 – DASHBOARD APPLICATION

Develop a professional analytics dashboard using Streamlit.

Dashboard pages:

Executive Intelligence

Displays global funding totals, number of programs, and top sectors.

Funding Opportunities Explorer

Allows users to browse funding opportunities with filters.

Sector Intelligence

Shows AI-detected sector trends and sector funding distribution.

Regional Insights

Displays geographic funding distribution.

Search functionality:

search by sector
search by funding amount
search by region

Ensure responsive layout and professional UI.

---

STEP 9 – TESTING

Create automated tests using pytest.

Tests should validate:

data cleaning logic
database insertion
sector classification
analytics calculations

---

STEP 10 – DOCUMENTATION

Write a professional README that includes:

project overview
problem statement
architecture description
technology stack
installation instructions
dashboard explanation
future roadmap

---

FINAL RESULT

The final system should resemble a real-world innovation intelligence platform used by venture capital firms, consulting companies, and business development teams.
