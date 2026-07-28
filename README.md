# 📊 Customer Segmentation Studio

> A desktop analytics application that clusters customers into actionable marketing segments and turns the results into concrete campaign strategy — not just a scatter plot.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Tkinter](https://img.shields.io/badge/UI-Tkinter-2E86AB)
![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E)
![Status](https://img.shields.io/badge/Status-Educational%20Project-yellow)

---

## 📖 Table of Contents

- [Problem Statement](#-problem-statement)
- [Solution](#-solution)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 📈 Problem Statement

Marketing teams frequently treat their entire customer base with the same campaigns, offers, and budget allocation. Without a data-driven way to group customers by real behavioral differences, high-value customers get under-served and low-value ones get over-invested in — and there's no way to catch anomalies or measure ROI per group.

## 🚀 Solution

**Customer Segmentation Studio** clusters customers using multiple algorithms, lets you compare which one fits your data best, and then builds out the *business* layer on top: lifetime value simulation, anomaly detection, auto-drafted campaigns, and feature-importance analysis — so segmentation turns into an action plan, not just a chart.

## ✅ Key Features

**Clustering & Analysis**
- **Algorithm Lab** — run K-Means, DBSCAN, and Agglomerative Clustering side-by-side and compare silhouette scores before choosing a winner
- **Feature Insights** — correlation heatmap + ANOVA feature-importance ranking showing which features actually drive segmentation
- **Animated 3D cluster view**
- **Elbow-method style comparisons** and segment profiles

**Business Intelligence**
- **CLV & ROI Simulator** — estimate Customer Lifetime Value per segment from your own order value, frequency, retention, and margin assumptions, with suggested marketing budget allocation
- **Anomaly Detection** — Isolation Forest flags unusual customers inside each segment for manual review
- **Campaign Studio** — auto-drafts an editable, segment-tailored marketing email (subject + body), exportable to text

**Workflow**
- Predict Segment — score a brand-new customer against the last trained model instantly
- Compare Runs — put any two saved segmentation runs side-by-side
- Searchable / exportable Data Explorer
- Run history (SQLite) and statistics dashboard
- Segment profile PDF export

## 🛠️ Tech Stack

| Layer            | Technology                                                  |
|-------------------|--------------------------------------------------------------|
| UI                | Tkinter + ttk                                                |
| Clustering        | scikit-learn (KMeans, DBSCAN, Agglomerative Clustering)      |
| Anomaly detection | scikit-learn (Isolation Forest)                              |
| Feature analysis  | scikit-learn (ANOVA F-test)                                  |
| Data              | pandas, NumPy                                                |
| Charts            | Matplotlib (incl. 3D)                                        |
| Storage           | SQLite                                                       |
| PDF export        | fpdf2                                                        |

## 🚀 Getting Started

```bash
git clone <your-repo-url>
cd customer-segmentation-studio
pip install scikit-learn matplotlib pandas numpy fpdf2
python Customer_Segmentation_Project_Z.py
```

> Tkinter ships with most Python installs. On Debian/Ubuntu, if missing: `sudo apt-get install python3-tk`

## 📁 Project Structure

```
customer-segmentation-studio/
├── Customer_Segmentation_Project_Z.py  # Main application
├── segmentation_runs.db                  # SQLite database (auto-created)
└── README.md
```


## 🔮 Future Improvements

- Support importing real customer datasets (CSV/Excel) beyond the synthetic demo data
- Add automated hyperparameter tuning for K-Means and DBSCAN
- Export the Campaign Studio drafts directly via an email API
- Add cohort-over-time segmentation tracking

## 👤 Author

Built as an independent learning project to practice unsupervised machine learning and turn a clustering model into a decision-support tool for marketing teams.

## 📄 License

MIT License — feel free to fork and build on this.

