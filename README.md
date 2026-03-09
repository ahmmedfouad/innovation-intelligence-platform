# Global Innovation & Funding Intelligence Platform

An enterprise-grade analytics platform that collects, processes, and analyzes global innovation funding opportunities, startup investment trends, and technology sector growth insights.

## Problem Statement

Business development teams, venture capital firms, and consulting companies need a centralized platform to identify funding opportunities, track emerging technology sectors, and make data-driven strategic decisions. This platform addresses that need by aggregating global funding data and applying AI-powered analysis.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard                           │
│  ┌──────────┐ ┌──────────────┐ ┌──────────┐ ┌───────────────┐ │
│  │Executive │ │   Funding    │ │  Sector  │ │   Regional    │ │
│  │Dashboard │ │  Explorer    │ │  Intel   │ │   Insights    │ │
│  └──────────┘ └──────────────┘ └──────────┘ └───────────────┘ │
├─────────────────────────────────────────────────────────────────┤
│                   Visualization Layer (Plotly)                   │
├─────────────────────────────────────────────────────────────────┤
│              Analytics & AI Analysis Engine                      │
│  ┌──────────────┐ ┌───────────────┐ ┌────────────────────────┐ │
│  │Market Analysis│ │Sector Classify│ │  Trend Detection       │ │
│  │Funding Stats  │ │(TF-IDF + NLP) │ │  (Linear Regression)   │ │
│  └──────────────┘ └───────────────┘ └────────────────────────┘ │
├─────────────────────────────────────────────────────────────────┤
│              Data Processing Pipeline                            │
│  ┌──────────────┐ ┌───────────────┐ ┌────────────────────────┐ │
│  │  Cleaning    │ │Transformation │ │  Feature Engineering   │ │
│  │ Dedup/Norm   │ │ Tiers/Regions │ │  Summaries/Aggregates  │ │
│  └──────────────┘ └───────────────┘ └────────────────────────┘ │
├─────────────────────────────────────────────────────────────────┤
│              Data Ingestion Layer                                │
│  ┌──────────────┐ ┌───────────────┐ ┌────────────────────────┐ │
│  │Web Scrapers  │ │API Collectors │ │  Sample Data Generator │ │
│  └──────────────┘ └───────────────┘ └────────────────────────┘ │
├─────────────────────────────────────────────────────────────────┤
│              Database Layer (SQLAlchemy + SQLite/PostgreSQL)     │
│  funding_programs │ sectors │ countries │ organizations │ ...   │
└─────────────────────────────────────────────────────────────────┘
```

## Technology Stack

| Category | Technologies |
|----------|-------------|
| Language | Python 3.10+ |
| Web Scraping | requests, BeautifulSoup4, lxml |
| Data Processing | pandas, numpy |
| Database | SQLAlchemy ORM, SQLite (dev), PostgreSQL (prod) |
| AI/NLP | scikit-learn (TF-IDF), NLTK, sentence-transformers |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Testing | pytest |

## Project Structure

```
innovation-intelligence-platform/
├── data/
│   ├── raw/                          # Raw scraped data
│   └── processed/                    # Cleaned, transformed data
├── src/
│   ├── ingestion/
│   │   ├── web_scrapers/             # Web scraping engine
│   │   └── api_collectors/           # API data collectors
│   ├── processing/
│   │   ├── data_cleaning/            # Dedup, normalize, validate
│   │   └── data_transformation/      # Feature engineering, aggregations
│   ├── database/
│   │   ├── models/                   # SQLAlchemy ORM schema
│   │   └── repositories/            # CRUD operations & queries
│   ├── ai_analysis/
│   │   ├── text_processing/          # NLP text cleaning & tokenization
│   │   ├── sector_classification/    # TF-IDF sector classifier
│   │   └── trend_detection/          # Trend & forecast analysis
│   ├── analytics/
│   │   ├── market_analysis/          # Global trends & top opportunities
│   │   └── funding_analysis/         # Sector/regional funding analysis
│   └── visualization/               # Plotly chart library
├── dashboard/
│   ├── app.py                        # Streamlit dashboard application
│   └── data_pipeline.py             # End-to-end data pipeline orchestrator
├── tests/                            # pytest test suite
├── notebooks/                        # Jupyter notebooks for exploration
├── docs/                             # Documentation
├── requirements.txt
├── project_spec.md
└── README.md
```

## Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager
- Git

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/innovation-intelligence-platform.git
cd innovation-intelligence-platform

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Configure environment variables
cp .env.example .env
# Edit .env with your own values
```

## Running the Application

### Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open at `http://localhost:8501`

### Run the Data Pipeline Manually

```bash
python -m dashboard.data_pipeline
```

### Generate Sample Data

```bash
python -m src.ingestion.web_scrapers.funding_scraper
```

### Run Tests

```bash
pytest tests/ -v
```

## Dashboard Pages

### 1. Executive Intelligence
- Global funding KPIs (total programs, funding, sectors, countries)
- Sector funding distribution charts
- Yearly funding trends
- Top funding programs

### 2. Funding Opportunities Explorer
- Searchable, filterable table of all funding programs
- Funding tier distribution
- CSV export functionality

### 3. Sector Intelligence
- AI-powered sector classification results
- Sector growth analysis with CAGR
- Emerging sector detection
- Sector-Region funding heatmap

### 4. Regional Insights
- Geographic funding treemap
- Regional and country-level analytics
- Funding forecast projections

## Key Features

- **250+ sample funding programs** across 15 technology sectors and 20 countries
- **AI-powered sector classification** using TF-IDF vectorization and cosine similarity
- **Emerging sector detection** based on year-over-year growth analysis
- **Interactive visualizations** with Plotly (bar, line, pie, treemap, radar, heatmap)
- **Full-text search** across program names and descriptions
- **Multi-dimensional filtering** by sector, country, funding range, and year
- **CSV data export** for offline analysis
- **PostgreSQL-ready schema** via SQLAlchemy ORM

## Database Schema

| Table | Description |
|-------|-------------|
| `funding_programs` | Central table with program details, amounts, deadlines |
| `sectors` | Technology sector taxonomy with hierarchy support |
| `countries` | Country reference data with region mapping |
| `organizations` | Funding organizations and recipients |
| `investments` | Disbursement/investment tracking |
| `applications` | Application status tracking |

## Future Roadmap

- [ ] Live web scraping integration with real funding portals
- [ ] Sentence-transformer embeddings for semantic sector matching
- [ ] PostgreSQL deployment with connection pooling
- [ ] User authentication and role-based access
- [ ] Email alerts for new funding opportunities
- [ ] REST API layer for programmatic access
- [ ] Advanced ML models for funding success prediction
- [ ] Integration with CRM systems (Salesforce, HubSpot)

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `FUNDING_API_KEY` | No | API key for live funding data ingestion |
| `DATABASE_URL` | No | Database connection string (defaults to SQLite) |

See [.env.example](.env.example) for a template.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "Add your feature"`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
- [ ] Multi-language support for international funding portals
- [ ] Real-time data streaming pipeline

## License

This project is for educational and professional development purposes.
