# Startup Investment Success Predictor

**Predictive analysis for evaluating startup outcomes** Developed using machine learning analysis of 196,553 companies from the Crunchbase dataset (2005-2013).

---

## Evaluation Criteria

The following features were identified as the most significant indicators of startup success (IPO or Acquisition):

| Feature | Criterion | Impact |
| --- | --- | --- |
| Company Age | 5+ years of operation | Highest weighted predictor |
| Speed to Funding | <2 years from founding | Significant positive correlation |
| Network Size | 5+ key relationships/advisors | 3.3x success multiplier |
| Investor Count | 3+ institutional investors | 3.5x success multiplier |
| Funding Progression | Standard Series A-B-C path | High correlation |
| Industry Sector | Semiconductor, Biotech, Security | Top performing sectors |
| Geography | USA, Israel, China | Primary innovation hubs |

---

## Key Findings and Data Analysis

### 1. Influence of Company Age

The model identifies company age as the primary predictor of success (18.2% weight).

* **Data Point:** Successful companies average 5,336 days (~14.6 years) vs. 2,780 days (~7.6 years) for failed ventures.
* **Implication:** Early-stage investments carry inherently higher risk due to a lack of proven execution capability and market fit.

### 2. Funding Velocity

The time elapsed between founding and the first funding round is the second most important feature (10.8% weight).

* **Observation:** High-quality opportunities typically attract institutional capital within 18-24 months. Prolonged timelines often correlate with difficulties in achieving product-market fit.

### 3. Network and Relationship Density

Successful companies exhibit significantly higher relationship counts (advisors, partners, and key hires).

* **Observation:** Successful entities average 3.3x more strategic relationships than unsuccessful ones. This network density correlates with a 141% increase in milestone achievement.

### 4. Investor Concentration

Data suggests that syndicated rounds with multiple institutional investors lead to better outcomes.

* **Observation:** Successful companies have 3.5x more investors on average. Multiple investors provide broader due diligence and a more diverse support network.

### 5. Capital Requirements

While successful companies raise significantly more capital ($9.4M average vs. $1.7M for failures), this is generally a reflection of progress rather than a direct cause of success. Adequate runway to reach specific milestones is the critical metric.

---

## Sector and Geographic Performance

### Success Rates by Industry

| Category | Success Rate | Risk Profile |
| --- | --- | --- |
| Semiconductor | 29.7% | Low |
| Biotech | 15.8% | Low |
| Security | 12.6% | Low |
| Enterprise | 10.4% | Low |
| Mobile | 6.8% | Moderate |
| Web | 6.7% | Moderate |
| E-commerce | 3.3% | High |
| Education | 1.2% | High |
| Sports | 0.7% | High |
| Pets | 0.0% | Extreme |

### Success Rates by Geography

| Country | Success Rate | Avg Funding |
| --- | --- | --- |
| USA | 11.4% | $6.0M |
| China | 10.1% | $14.6M |
| Israel | 9.7% | $4.3M |
| Norway | 9.2% | $3.4M |
| Taiwan | 8.4% | $4.2M |
| India | 1.3% | $1.6M |

---

## Funding Stage Analysis

The success rate increases significantly as a company moves through the standard funding hierarchy, effectively de-risking the investment at each stage.

| Round Type | Success Rate |
| --- | --- |
| Series C+ | 23.7% |
| Series B | 18.9% |
| Series A | 13.1% |
| Venture | 10.2% |
| Angel | 5.9% |
| Crowdfunding | 0.9% |

---

## Model Performance

| Model | Objective | Accuracy/Metric |
| --- | --- | --- |
| Gradient Boosting | Success Prediction | 90.64% |
| Random Forest | Success Prediction | 90.39% |
| Random Forest | Funding Prediction | R² = 0.9995 |
| K-Means | Company Clustering | 5 Segments |

---

## Repository Structure

```
├── startup_analysis.py          # Main analysis and modeling script
├── README.md                    # Project documentation
├── analysis_outputs/
│   ├── 01_eda_overview.png      # Data distribution visualizations
│   ├── 02_correlation_matrix.png
│   ├── 03_success_feature_importance.png
│   ├── 04_funding_prediction.png
│   ├── 05_clustering_analysis.png
│   ├── 06_outcome_confusion_matrix.png
│   ├── 07_success_patterns.png
│   ├── feature_importance.csv
│   ├── cluster_profiles.csv
│   ├── category_success_rates.csv
│   ├── country_success_rates.csv
│   └── model_performance.csv

```

---

## Installation and Usage

```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn kagglehub

# Set Kaggle API token
export KAGGLE_API_TOKEN=your_token_here

# Run analysis
python startup_analysis.py

```

---

## Limitations and Constraints

1. **Survivorship Bias:** The dataset primarily includes companies that reached a threshold of visibility or funding.
2. **Temporal Relevance:** Historical data (2005-2013) may not reflect current shifts in AI or Web3 sectors.
3. **Success Definition:** Success is defined as a binary outcome (IPO/Acquisition), which may overlook highly profitable private companies.
4. **Geographic Distribution:** The dataset is heavily weighted toward US-based entities.

---

## Data Source

* **Dataset:** Crunchbase Startup Investments
* **Source:** Kaggle (justinas/startup-investments)

---

## License

MIT License
