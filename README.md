# Commercial Transaction Anomaly Detection

An end-to-end project for detecting and explaining unusual commercial transactions using Python, statistical methods, Machine Learning, and Power BI.

## Project Objectives

- Identify data-quality errors in commercial transactions.
- Detect statistically unusual transactions.
- Apply Isolation Forest for anomaly detection.
- Assign anomaly scores and explain detected cases.
- Visualize results through an interactive Power BI dashboard.

## Project Structure

```text
Groupe3-Sujet11/
├── data/
├── docs/
├── notebooks/
├── outputs/
├── powerbi/
├── src/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Current Progress

- [x] Business framing and dataset selection
- [x] Data preparation and exploratory analysis
- [x] Anomaly detection model
- [x] Python pipeline organization and automated tests
- [ ] Power BI dashboard
- [ ] Integration and final validation

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Jupyter Notebook
- Power BI

## Getting Started

Clone the repository:

```bash
git clone https://github.com/EngineerAhmedMezghani/Groupe3-Sujet11.git
cd Groupe3-Sujet11
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the anomaly detection pipeline:

```bash
python -m src.pipeline --input data/transactions.csv --output outputs
```

Run the automated test suite:

```bash
pytest -v
```

## Team

- Ahmed Mezghani — Product Owner / Technical Mentor
- Amin Frikha — Contributor
- Mahmoud Elloumi — Contributor
- Donia Bahloul — Contributor