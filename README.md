# 🛒 TrustCart — Marketplace Trust Intelligence & E-Commerce Sales Analytics

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Production Ready](https://img.shields.io/badge/Status-Production%20Ready-success.svg)]()

> **An enterprise-grade marketplace trust intelligence system, predictive risk scoring pipeline, and exploratory data analytics framework built on Brazilian E-Commerce data (Olist).**

---

## 📌 Executive Summary

Modern e-commerce marketplaces suffer from information asymmetry: raw customer review ratings are noisy, sparse, and frequently lag actual operational failure. On Olist:
- The **median seller has only 6 orders** and the **median product has only 1 order**.
- Relying on raw 1–5 star ratings leads to extreme noise, unmerited penalization of new sellers, and undetected high-risk churn.
- **Delivery delay is the #1 driver of customer churn and platform dissatisfaction**: failed, stuck, and late orders account for **9.5% of total orders but drive 43% of all 1-star and 2-star negative reviews**.

**TrustCart** resolves this by deploying an **Empirical Bayes Shrinkage Engine**, a multi-tiered **Trust & Risk Scoring Framework**, and an **NLP Review Intelligence Pipeline** capable of predicting fulfillment bottlenecks, identifying high-risk actors, and delivering 11 prioritized business interventions.

```
Platform Scope (Sep 2016 – Oct 2018):
├── 99,441 Orders
├── 96,096 Customers
├── 3,095 Sellers
├── 32,951 Products
└── 98,673 Reviews (42,479 containing freeform text)
Platform Baseline Bad-Review Rate: 14.7%
```
<img width="1824" height="3522" alt="mermaid-diagram" src="https://github.com/user-attachments/assets/f74f9bc4-2e59-4c3d-9488-74f75b43570f" />

---

## 🗺️ Entity Relationship Architecture

The data architecture harmonizes 9 relational entities across transactions, logistics, customer touchpoints, and review feedback:

![Olist Dataset Entity Relationship Diagram](Dataset-relationship.png)

### Core Relational Schema

| Entity | Description | Key Identifier |
| :--- | :--- | :--- |
| **`olist_orders_dataset`** | Central transaction backbone tracking status and milestone timestamps | `order_id` |
| **`olist_order_items_dataset`** | Line-item order breakdown linking products, sellers, prices, and freight | `order_id`, `order_item_id` |
| **`olist_order_reviews_dataset`** | Customer satisfaction ratings, titles, comments, and survey timestamps | `review_id`, `order_id` |
| **`olist_order_payments_dataset`** | Payment methods (Credit Card, Boleto, Voucher, Debit) and installments | `order_id` |
| **`olist_customers_dataset`** | Unique customer identity and demographic state/city mappings | `customer_id`, `customer_unique_id` |
| **`olist_sellers_dataset`** | Seller registry, operational locations, and fulfillment hubs | `seller_id` |
| **`olist_products_dataset`** | Product catalog specifications, dimensions, weight, and categories | `product_id` |
| **`olist_geolocation_dataset`** | High-density geospatial coordinates mapping Brazilian zip codes | `geolocation_zip_code_prefix` |
| **`product_category_name_translation`** | Bilingual translation dictionary (Portuguese to English) | `product_category_name` |

---

flowchart TD
    A["RAW OLIST DATA<br/>9 Relational CSV Tables<br/>Orders • Items • Customers • Sellers<br/>Payments • Shipping • Reviews"]

    B["DATA QUALITY & AUDIT<br/>load.py<br/>Deduplication • Missing Values<br/>Schema Validation • Referential Integrity"]

    C["FEATURE ENGINEERING<br/>features.py<br/>Order-Level • Seller-Level<br/>Product-Level • Customer-Level Features"]

    A --> B --> C

    C --> D1["LOGISTICS & FULFILLMENT INTELLIGENCE<br/>Delivery Delays • Shipping Limits<br/>Stuck Orders • Freight Distance"]

    C --> D2["REVIEW NLP INTELLIGENCE<br/>reviews.py<br/>Text Cleaning • Sentiment Analysis<br/>Review Integrity Signals"]

    D2 --> E1["SENTIMENT CLASSIFICATION<br/>TF-IDF + Logistic Regression<br/>Out-of-Fold AUC: 0.978"]

    D2 --> E2["REVIEW INTEGRITY & TOPIC ANALYSIS<br/>Suspicious Review Flags<br/>16 Themes: 12 Complaints + 4 Praise"]

    D1 --> F["EMPIRICAL BAYES SCORING ENGINE"]
    E1 --> F
    E2 --> F

    F --> G1["SELLER RISK SCORE<br/>0–100"]
    F --> G2["PRODUCT RISK SCORE<br/>0–100"]
    F --> G3["CUSTOMER EXPERIENCE SCORE<br/>0–100"]

    G1 --> H["UNIFIED TRUST SCORE ENGINE"]
    G2 --> H
    G3 --> H

    H --> I["TRUST SCORE<br/>55% Inverted Risk<br/>45% Review Intelligence"]

    I --> J["TRUST TIER CLASSIFICATION<br/>Platinum • Trusted • Watch<br/>High Risk • Unrated"]

    J --> K["OUT-OF-TIME BACKTESTING<br/>backtest.py<br/>Train: Before Feb 2018<br/>Test: March 2018 Onward"]

    K --> L["STRATEGIC ACTION ENGINE<br/>11 Prioritized Interventions<br/>P1 • P2 • P3"]

    L --> M["BUSINESS DECISION SUPPORT<br/>Seller Monitoring<br/>Product Investigation<br/>Customer Experience Improvement"]

    classDef source fill:#243b53,color:#fff,stroke:#486581
    classDef process fill:#e8f1fb,color:#172b4d,stroke:#4c78a8
    classDef intelligence fill:#e5f5ed,color:#174c35,stroke:#299764
    classDef scoring fill:#fff1d6,color:#674400,stroke:#d69e36
    classDef output fill:#eee8ff,color:#38246b,stroke:#8064c2

    class A source
    class B,C process
    class D1,D2,E1,E2 intelligence
    class F,G1,G2,G3,H scoring
    class I,J,K,L,M output


---

## 🔬 M Empirical Bayes Shrinkage & Scoring Weights

### 1. Empirical Bayes Shrinkage
Because over 60% of sellers and 95% of products have low sample counts, observed empirical rates are shrunk toward a collective platform prior:

$$\hat{p}_i = \frac{n_i \cdot r_i + k \cdot p_{\text{prior}}}{n_i + k}$$

- $n_i$: Attributable order volume of entity $i$
- $r_i$: Raw observed rate for entity $i$
- $p_{\text{prior}}$: Platform benchmark (for sellers/customers) or category benchmark (for products)
- $k$: Estimated prior strength parameter (e.g., $k=33.7$ pseudo-orders for seller bad reviews, $k=54.2$ for lateness)

### 2. Multi-Component Weighting Matrix

| Dimension | Component Indicator | Weight | Operational Significance |
| :--- | :--- | :---: | :--- |
| **Seller Risk** | `late_rate` | **25%** | Percentage of orders delivered past estimated date |
| | `bad_review_rate` | **30%** | Share of reviews with 1 or 2 stars (EB shrunk) |
| | `fail_rate` | **20%** | Cancellations and stuck orders exceeding promised date + 7d |
| | `ship_miss_rate` | **15%** | Failure to hand package to carrier before shipping deadline |
| | `handling_days` | **10%** | Average seller dispatch latency |
| **Product Risk** | `bad_review_rate` | **45%** | Shrunk against specific product category prior |
| | `late_rate` | **15%** | Vulnerability to shipping delays (dimensions/weight) |
| | `fail_rate` | **10%** | Stockouts and order cancellations |
| | `freight_ratio` | **10%** | Shipping cost relative to product retail price |
| | `logistics_complexity` | **10%** | Physical cubic volume and weight friction |
| | `listing_weakness` | **10%** | Missing descriptions, single-photo listings |
| **Customer Experience** | `fail_rate` | **30%** | Severe friction: cancelled or lost deliveries |
| | `late_rate` | **20%** | Delivery delay severity experienced |
| | `bad_review_rate` | **20%** | Historic negative review propensity |
| | `payment_stress` | **20%** | High installment counts, payment failure points |
| | `friction` | **10%** | Multi-voucher or multi-card payment splits |
| **Review Intelligence** | `avg_score` | **40%** | Shrunk mean rating |
| | `severe_complaint_rate`| **25%** | Frequency of critical complaint topics (not received, defective) |
| | `text_sentiment` | **20%** | NLP model polarity score on review comments |
| | `praise_rate` | **15%** | Positive sentiment reinforcement topics |

---

## 📊 Trust Tier Distributions

Entities are classified into 5 standardized operational trust tiers based on composite scores:
- 🟢 **Platinum** (Score $\ge 85$): Pristine fulfillment track record
- 🔵 **Trusted** ($65 \le \text{Score} < 85$): Dependable marketplace performers
- 🟡 **Watch** ($40 \le \text{Score} < 65$): Elevated friction; monitored for degradation
- 🔴 **High Risk** ($\text{Score} < 40$): Confirmed operational liabilities requiring intervention
- ⚪ **Unrated** ($< 10$ attributable orders): Insufficient historical data

### Seller Tier Breakdown
```
Platinum   ████ 130 sellers (11.7% GMV)  | Bad-Review Rate: 6.6%  | Avg Stars: 4.44
Trusted    ████████████ 474 sellers (31.7% GMV) | Bad-Review Rate: 9.8%  | Avg Stars: 4.28
Watch      ████████████ 466 sellers (32.4% GMV) | Bad-Review Rate: 15.3% | Avg Stars: 4.05
High Risk  ████ 177 sellers (14.7% GMV)  | Bad-Review Rate: 24.5% | Avg Stars: 3.67
Unrated    ████████████████████ 1,848 sellers (9.6% GMV)
```

> [!IMPORTANT]
> **Key Insight**: Just **177 High-Risk sellers (14% of rated sellers)** generate **23% of all platform negative reviews**. Proactive enforcement on these sellers directly protects marketplace retention.

---

## 🧪 Out-of-Time Backtesting & Validation

To prove that Trust Scores predict future performance rather than overfitting past data, the model was validated using an **out-of-time longitudinal split**:
- **Training Window**: Orders placed prior to **01 Feb 2018** (52,111 orders; 751 rated sellers)
- **Gap Period**: February 2018 (30-day review maturity buffer)
- **Evaluation Window**: Orders from **01 Mar 2018 onward** (29,607 unseen test orders across 335 evaluable sellers)

### Test Window Performance by Training Trust Quintile

| Trust Quintile (Train) | Test Orders | Future Bad-Review Rate | Future Late Rate | Future Dispatch Failure | Future Avg Stars |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q1 (Lowest Trust)** | 4,588 | **18.0%** | **8.0%** | **1.8%** | **3.94** |
| **Q2** | 4,657 | 14.3% | 7.3% | 1.5% | 4.08 |
| **Q3** | 4,643 | 12.0% | 7.5% | 1.5% | 4.19 |
| **Q4** | 5,156 | 11.5% | 6.9% | 1.7% | 4.21 |
| **Q5 (Highest Trust)** | 4,029 | **9.7%** | **6.9%** | **1.2%** | **4.32** |

- **Separation Power**: Buyers purchasing from Q1 sellers experienced **nearly 2× the rate of bad reviews** compared to Q5 sellers (18.0% vs 9.7%).
- **Predictive Superiority on Operational Failure**: When predicting future missed shipping limits, the **Risk Score achieved an AUC of 0.627**, heavily outperforming raw average stars (0.567).
- **Seller Trait Persistence**: Seller handling speed is the most persistent operational trait over time (rank correlation **0.68** between historical and future windows).

---

## 📓 Notebook Directory & Analysis Modules

The repository is modularized into dedicated research and modeling notebooks in `notebook/`:

```
notebook/
├── 01_olist_data_audit.ipynb          # Hygiene, schema verification, missingness, duplicate handling
├── 02_delivery_risk_modeling.ipynb    # Carrier delay analytics, distance calculations, bottleneck modeling
├── 03_customer_dissatisfaction.ipynb  # Customer lifecycle, repeat purchase dynamics, churn modeling
├── 04_fake_review_detection.ipynb     # NLP text analysis, TF-IDF + LogReg (AUC 0.978), review integrity
├── 05_shap_explainability.ipynb       # Model interpretability, TreeSHAP values, global feature importance
└── Olist Data Analysis.ipynb          # Full exploratory data analysis: revenue, RFM, seasonality, geographics
```

### Module Highlights:
1. **`01_olist_data_audit.ipynb`**:
   - Audits 9 datasets for referential integrity.
   - Detects and resolves deduplication rules (e.g. keeping latest review per order).
2. **`02_delivery_risk_modeling.ipynb`**:
   - Compares promised delivery date estimates against carrier actuals.
   - Discovers that carrier transit time variance drives dissatisfaction exponentially once past 7 days late.
3. **`03_customer_dissatisfaction.ipynb`**:
   - Analyzes repeat purchase behavior (only **3.1% of Olist customers reorder**).
   - Demonstrates that service recovery must be justified on escalation and brand protection rather than retention revenue.
4. **`04_fake_review_detection.ipynb`**:
   - NLP pipeline analyzing 42,479 freeform review comments.
   - Classifies review text into 16 topic clusters (12 complaint topics, 4 praise topics).
   - Identifies **491 integrity mismatch reviews** (e.g., 5-star rating with scathing complaint text or 1-star rating praising the seller).
5. **`05_shap_explainability.ipynb`**:
   - Evaluates non-linear feature interactions using SHAP summary and dependence plots.
   - Proves that dispatch latency and carrier transit time dominate seller trust deficits.

---

## 🎯 Strategic Business Recommendations

Based on empirical evidence, 11 prioritized business initiatives were developed:

| Rank | Priority | Strategic Theme | Business Owner | Key Empirical Finding | Recommended Action | Quantified Impact |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **P1** | **Delivery Reliability** | Logistics | Late/failed orders are 9.5% of total but drive 43% of bad reviews (bad review rate 9.3% on time vs 79% when >7d late). | Implement carrier SLAs with lane penalties, dynamic promised-date padding, and proactive delay warnings. | **~5,349 avoidable bad reviews** (37% of all negative reviews). |
| **2** | **P1** | **Seller Risk Concentration** | Trust & Safety | 177 High-Risk sellers (14% of rated sellers) generate 16% of GMV but 23% of all bad reviews. | Tiered governance: audit confirmed violators, 60-day improvement plans, trust-weighted search ranking. | **~1,441 bad reviews avoided** if High-Risk sellers meet platform averages. |
| **3** | **P1** | **Stuck Order Remediation** | Logistics & Support | 1,728 orders were stuck in processing/shipped past promised date (R$ 272,850 GMV; 76% bad-review rate). | Auto-trigger automated resolution at Promised Date + 7 days (auto-trace, instant refund/re-ship + voucher). | **1,728 orders / R$ 272,850** in open customer value resolved. |
| **4** | **P1** | **Regional Logistics Hotspots** | Logistics | Rio de Janeiro (RJ) late rate is 12.1% (981 excess late orders) vs 4.5% baseline in SP/MG/PR over identical distances. | Dedicated carrier audit for RJ, BA, SC, ES; localized fulfillment routing to nearer regional sellers. | **~800 avoidable bad reviews** across the 4 underperforming states. |
| **5** | **P1** | **Seller Dispatch Discipline** | Seller Ops | Orders dispatched past shipping limit (9.1%) have a 24.4% bad review rate. Handling time persists at 0.68 correlation. | Automatic warnings at 80% window expiration; temporary payout holds for chronic late-dispatch sellers. | **~1,051 excess bad reviews** mitigated. |
| **6** | **P2** | **Pre-Delivery Early Warning** | Customer Care | 4,976 orders reviewed prior to physical arrival averaged a disastrous 1.9 stars (93% not-received). | Treat pre-delivery reviews as live alerts: dispatch carrier trace while parcel is still in transit. | **4,976 intercepted orders**; ~3,613 negative reviews prevented. |
| **7** | **P2** | **Customer Service Recovery** | CRM & Care | 9,451 customers suffered severe failures (R$ 1.77M spend). Repeat rate is 3.1% regardless of first experience. | Launch priority service recovery queue ordered by Customer Risk Score; focus on brand defense. | **9,451 customer accounts** systematically protected. |
| **8** | **P2** | **Non-Delivery Fast-Lane** | Customer Care | 28.7% of 1-2 star text cites non-delivery; 83 reviews cite legal / consumer protection threats (PROCON). | Dedicated 1-click refund workflow for non-delivered goods; automated escalation routing for legal keywords. | Substantial reduction in legal and regulatory friction. |
| **9** | **P2** | **Category Bottlenecks** | Category Ops | Bad reviews concentrate in Computers & Accessories (15.3%), Bed & Bath (14.9%), and Office Furniture (21.5%). | Office furniture: bundle/parts verification; Computers: QA inspections; Bed & Bath: dimension specs update. | **~293 excess bad reviews** eliminated across 3 categories. |
| **10** | **P3** | **Review Text Integrity** | Trust & Safety | 491 reviews contradict their star ratings (292 high-star/negative-text, 199 low-star/positive-text). | Real-time UI validation: prompt buyer to confirm rating when text polarity disagrees with star selection. | Improved clean rating data and fairer seller attribution. |
| **11** | **P3** | **Freight & Listing Completeness**| Merchandising | Freight friction only spikes when freight is >50% of item value (16.9% bad reviews); 1-photo listings underperform. | Enforce minimum listing standards (>= 3 photos, full dimensions); target freight subsidies only above 50% ratio. | Catalog hygiene and optimized marketing subsidy spend. |

---

## 📁 Repository Directory Structure

```
olist_works_for_trustcard/
├── README.md                                    # Master project documentation
├── .gitignore                                   # Ignore rule definitions
├── Dataset-relationship.png                     # Relational schema architecture
├── customer_items_orders_joined.png             # SQL query join visualization
├── customer_orders_orderpayments.png            # Payment & customer relationship
├── olist_sql1.png                               # Analytical SQL pipeline visualization
├── orderitemsandorderreviews.png                # Review-order correlation visualization
├── Olist Data Dictionary.pdf                    # Complete tabular metadata reference
├── Sales Analysis Dashboardsee.pdf              # Comprehensive PDF sales dashboard
├── dataset/
│   ├── olist_orders_dataset.csv                 # Core transaction status and timestamps
│   ├── olist_customers_dataset.csv              # Customer registry and demographics
│   ├── olist_order_items_dataset.csv            # Line item prices, freight, seller links
│   ├── olist_order_payments_dataset.csv         # Payment methods, installments, amounts
│   ├── olist_order_reviews_dataset.csv          # Ratings, titles, review timestamps
│   ├── olist_products_dataset.csv               # Product catalog dimensions and weights
│   ├── olist_sellers_dataset.csv                # Seller locations and identifiers
│   ├── olist_geolocation_dataset.csv            # Zip-code geospatial coordinates
│   ├── product_category_name_translation.csv    # Portuguese-to-English translation
│   ├── public_reviews_dataset_cleaned.csv.gz    # Compressed NLP review dataset (61.36 MB)
│   ├── reports/
│   │   └── TRUST_INTELLIGENCE_REPORT.md         # Full mathematical & empirical report
│   ├── scores/
│   │   ├── seller_trust_scores.csv              # Seller scores, empirical Bayes rates, tiers
│   │   ├── product_trust_scores.csv             # Product scores and category priors
│   │   ├── customer_risk_scores.csv             # Customer friction and risk ratings
│   │   ├── category_scores.csv                  # Category-level trust rollups
│   │   └── business_recommendations.csv         # Structured recommendations dataset
│   └── supporting_tables/
│       ├── pipeline_summary.json                # Complete summary metrics and parameters
│       ├── order_features.csv.gz                # Precomputed order-level feature table
│       ├── backtest_seller_quintiles.csv        # Out-of-time evaluation quintile splits
│       ├── backtest_seller_tiers.csv            # Out-of-time tier performance
│       ├── review_topic_summary.csv             # NLP topic frequencies and sentiment
│       ├── table_complaint_topics.csv           # Complaint breakdown by star rating
│       ├── table_state_logistics.csv            # State-by-state latency and hotspot rates
│       └── table_handling_buckets.csv           # Seller dispatch time impact
└── notebook/
    ├── 01_olist_data_audit.ipynb                # Data audit & integrity checks
    ├── 02_delivery_risk_modeling.ipynb          # Carrier delay & delivery modeling
    ├── 03_customer_dissatisfaction.ipynb        # Churn dynamics & satisfaction drivers
    ├── 04_fake_review_detection.ipynb           # NLP sentiment & review integrity pipeline
    ├── 05_shap_explainability.ipynb             # TreeSHAP feature importance & interpretability
    └── Olist Data Analysis.ipynb                # End-to-end exploratory sales analysis
```

---

## 🚀 Quickstart & Setup Guide

### 1. Clone the Repository
```bash
git clone https://github.com/2KRISHNAYADAV/olist_works_for_trustcard.git
cd olist_works_for_trustcard
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create virtual environment
python -m venv venv

# Activate on Windows:
venv\Scripts\activate
# Activate on macOS/Linux:
# source venv/bin/activate

# Install required packages
pip install pandas numpy scikit-learn matplotlib seaborn jupyter shap
```

### 3. Launch Jupyter Notebooks
```bash
jupyter notebook
```
Navigate to `notebook/` to execute any of the analytical modules.

---

## 📜 License & Citation

This project is open-source under the [MIT License](LICENSE). 
Dataset credits to [Olist](https://olist.com/) and [Kaggle Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
Developed for **TrustCart Marketplace Analytics**.
