# 📊 Startup Investment Success Predictor

> **Data-Driven Framework for Evaluating Startup Investments**  
> Based on ML analysis of 196,553 companies from Crunchbase (2005-2013)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![ML](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org)
[![Accuracy](https://img.shields.io/badge/Accuracy-90.6%25-brightgreen.svg)](#model-performance)

---

## 🎯 Quick Investment Checklist

Use this evidence-based checklist when evaluating any startup:

| Signal | What to Look For | Impact |
|--------|------------------|--------|
| ✅ **Company Age** | 5+ years operating | **Most important** predictor |
| ✅ **Time to First Funding** | <2 years from founding | Strong indicator |
| ✅ **Network Size** | 5+ key relationships/advisors | 3.3x success boost |
| ✅ **Investor Count** | 3+ institutional investors | 3.5x success boost |
| ✅ **Funding Progression** | Series A→B→C pattern | High correlation |
| ✅ **Industry** | Semiconductor, Biotech, Security | Top performing sectors |
| ✅ **Geography** | USA, Israel, China | Innovation hubs |

---

## 📈 Key Investment Conclusions

### 1. The "Survivor's Advantage" — Company Age Matters Most

```
FINDING: Company age is the #1 predictor of success (18.2% model weight)
```

**What this means:**
- Older companies have **proven market fit** and **execution capability**
- Successful companies average **5,336 days** (~14.6 years) vs **2,780 days** (~7.6 years) for failures
- **Early-stage investments are inherently riskier** — the data confirms this

**Investment Rule:**
> Prefer companies with 3-5+ years of operating history. If investing early-stage, require exceptional team credentials or traction metrics to compensate for age risk.

---

### 2. The "Funding Velocity" Signal — Speed to First Investment

```
FINDING: Days-to-first-funding is the #2 predictor (10.8% model weight)
```

**What this means:**
- Companies that attract funding quickly are **pre-validated by other investors**
- Smart money moves fast on quality opportunities
- Prolonged fundraising often signals **product-market fit issues**

**Investment Rule:**
> Companies should raise their first institutional round within 18-24 months of founding. Longer timelines require justification (bootstrapping by choice, regulatory delays, etc.).

---

### 3. The "Network Effect" — Relationships Drive Outcomes

```
FINDING: # of relationships shows 3.3x higher in successful companies
```

**What this means:**
- Founders with **strong networks** get better advisors, partnerships, and exit opportunities
- Well-connected companies have **141% more milestones** logged
- Network = access to talent, customers, and acquirers

**Investment Rule:**
> Evaluate the founder's LinkedIn connections, advisor board quality, and partnership announcements. Prefer teams with demonstrated industry connections.

---

### 4. The "Smart Money Density" — More Investors = Better Outcomes

```
FINDING: Successful companies have 3.5x more investors on average
```

**What this means:**
- Multiple investors = **more due diligence** performed
- Syndicated rounds bring **diverse expertise** and **broader networks**
- More investors = more board-level guidance

**Investment Rule:**
> Prefer rounds with 2-3+ institutional co-investors. Solo investor rounds in later stages may indicate limited market interest.

---

### 5. The "Capital Efficiency" Paradox

```
FINDING: Successful companies raise 5.6x more capital
```

**What this means:**
- It takes significant capital to reach liquidity events
- **Average successful exit:** $9.4M raised
- **Average failure:** $1.7M raised

**BUT — Important nuance:**
- Raising more doesn't *cause* success
- Great companies *can* raise more because they demonstrate progress

**Investment Rule:**
> Ensure the startup has a realistic funding runway plan. Check if they can reach key milestones before running out of capital. Avoid companies with 6-month runway post-investment.

---

### 6. The "Industry Alpha" — Sector Selection Matters Significantly

| <Category | Success Rate | Risk Level |
|----------|--------------|------------|
| 🟢 Semiconductor | **29.7%** | Lower |
| 🟢 Biotech | **15.8%** | Lower |
| 🟢 Security | **12.6%** | Lower |
| 🟢 Enterprise | **10.4%** | Lower |
| 🟡 Mobile | 6.8% | Medium |
| 🟡 Web | 6.7% | Medium |
| 🟡 E-commerce | 3.3% | High |
| 🔴 Education | 1.2% | Very High |
| 🔴 Sports | 0.7% | Very High |
| 🔴 Pets | 0.0% | Extreme |

**Investment Rule:**
> Weight your portfolio toward **B2B, deep tech, and enterprise sectors**. Consumer and lifestyle categories have significantly lower base rates of success.

---

### 7. The "Geography Premium" — Location Still Matters

| Country | Success Rate | Avg Funding |
|---------|--------------|-------------|
| 🇺🇸 USA | **11.4%** | $6.0M |
| 🇨🇳 China | **10.1%** | $14.6M |
| 🇮🇱 Israel | **9.7%** | $4.3M |
| 🇳🇴 Norway | **9.2%** | $3.4M |
| 🇹🇼 Taiwan | **8.4%** | $4.2M |
| 🇮🇳 India | **1.3%** | $1.6M |

**Why this matters:**
- Innovation ecosystems cluster in specific geographies
- Access to talent, capital, and customers varies significantly
- Exit markets (IPO, M&A) are more active in certain regions

**Investment Rule:**
> For international investments, heavily weight US, Israel, or established EU hubs. Emerging markets require higher conviction and local expertise.

---

### 8. The "Funding Round Type" Hierarchy

| Round Type | Success Rate | Signal |
|------------|--------------|--------|
| Series C+ | **23.7%** | Strong validation |
| Series B | **18.9%** | Growth confirmed |
| Series A | **13.1%** | Early traction |
| Venture | **10.2%** | Standard risk |
| Angel | **5.9%** | High risk |
| Crowdfunding | **0.9%** | Highest risk |

**Investment Rule:**
> Each successive round significantly de-risks the investment. Crowdfunded companies have nearly **26x lower** success rates than Series C+ companies. Match your risk tolerance to round stage.

---

## 🔬 Model Performance

| Model | Task | Accuracy |
|-------|------|----------|
| Gradient Boosting | Success Prediction | **90.64%** |
| Random Forest | Success Prediction | **90.39%** |
| Random Forest | Funding Prediction | R² = **0.9995** |
| K-Means | Company Clustering | 5 distinct segments |

---

## 📁 Repository Structure

```
├── startup_analysis.py          # Main analysis script
├── README.md                    # This file
├── analysis_outputs/
│   ├── 01_eda_overview.png     # Exploratory data analysis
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

## 🚀 Quick Start

```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn kagglehub

# Set Kaggle API token
export KAGGLE_API_TOKEN=your_token_here

# Run analysis
python startup_analysis.py
```

---

## ⚠️ Limitations & Caveats

1. **Survivorship Bias**: Dataset only includes companies that received some level of attention/funding
2. **Historical Data**: Patterns from 2005-2013 may not fully apply to current markets
3. **Definition of Success**: Binary success (IPO/Acquisition) excludes profitable private companies
4. **Geographic Bias**: Heavy representation of US companies
5. **Correlation ≠ Causation**: These are associative patterns, not guaranteed predictors

---

## 📚 Citation

```
Dataset: Crunchbase Startup Investments
Source: Kaggle (justinas/startup-investments)
Analysis: ML-based pattern extraction with Random Forest & Gradient Boosting
```

---

## 📄 License

MIT License - Free to use with attribution

---

**Made with 🧠 ML and 📊 Data**
