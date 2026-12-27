# The Confidence Ledger

### Explainable AI for Student Learning Risk

AI Innovation Hackathon 2026 | XAI Track | Challenge 1

**Developed by Waznah binti Haji Mohd Sallehin — Brunei Darussalam**

## Overview

The Confidence Ledger is an Explainable Artificial Intelligence (XAI) research prototype designed to explore student learning risk through transparent machine learning.

The system combines Random Forest and Logistic Regression to estimate academic risk, explain contributing factors, assess model agreement and explore hypothetical interventions.

Its purpose is to demonstrate how responsible AI could support educators in understanding learning difficulties while preserving human judgment.

## Key Features

| Feature | Description |
|---|---|
| Student Simulator | Adjustable student profiles with dynamic risk predictions. |
| Dual-Model Consensus | Compares Random Forest and Logistic Regression predictions. |
| Trust Score | A heuristic index ranging from 0 to 100. |
| Explainable AI | SHAP-based explanations of individual predictions. |
| Global Feature Importance | Analysis of contributing factors across the test dataset. |
| Counterfactual Planner | Explores hypothetical changes to model predictions. |
| Audit Ledger | Records prediction history for transparency. |
| Report Export | Generates downloadable reports for research purposes. |

## Run the Application

### Online Deployment

The application is designed for deployment through Streamlit Community Cloud.

1. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in using GitHub.
3. Select **Create app**.
4. Enter the following configuration:

| Configuration | Value |
|---|---|
| Repository | waznahHMS/student-risk-xai |
| Branch | main |
| Main file | app.py |
| Python | 3.11 |

5. Click **Deploy**.

GitHub Pages hosts the project documentation. The interactive Python application requires Streamlit hosting.

**Deployment status:** Pending live verification.

### Local Installation

Clone the repository:

```bash
git clone https://github.com/waznahHMS/student-risk-xai.git
cd student-risk-xai
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

Open http://localhost:8501 in a web browser.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Machine Learning | scikit-learn |
| Explainable AI | SHAP |
| Data Processing | pandas, NumPy |
| Visualization | Matplotlib |
| PDF Generation | fpdf2 |
| Version Control | GitHub |
| Application Hosting | Streamlit Community Cloud |

## System Architecture

```mermaid
flowchart TD
    A[UCI Student Performance Dataset] --> B[Data Preprocessing]
    B --> C[Random Forest]
    B --> D[Logistic Regression]
    C --> E[SHAP Explanations]
    C --> F[Model Consensus]
    D --> F
    E --> G[Trust Score]
    F --> G
    C --> H[Counterfactual Analysis]
    G --> I[Interactive Dashboard]
    H --> I
    E --> I
    I --> J[Audit Ledger]
    I --> K[Report Export]
```

## Dataset

The project uses the publicly available UCI Student Performance dataset.

- Dataset: Portuguese Student Performance
- Records: 649
- Target variable: Final academic grade (G3)
- Risk threshold: Final grade below 10
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance)

The earlier academic grades G1 and G2 are excluded from the prediction inputs to reduce dependence on prior assessment results.

If automatic dataset retrieval fails, download `student-por.csv` from UCI and place it inside the `data/` directory.

## Trust Score

The Confidence Ledger introduces an experimental composite trust score.

```text
Trust Score = 100 × (
    0.50 × Model Confidence
  + 0.30 × Model Agreement
  + 0.20 × Explanation Concentration
)
```

This score is a research heuristic. It is neither a calibrated probability of correctness nor a guarantee of model reliability.

## Model Evaluation

The system uses a reproducible training and testing split with a random seed of 42.

Evaluation includes:

- Classification accuracy
- ROC-AUC
- Model agreement
- Prediction confidence
- SHAP feature contributions

Performance results should be verified through actual model execution before being cited or used in further research.

## Repository Structure

```text
student-risk-xai/
├── app.py
├── requirements.txt
├── README.md
├── DEPLOY.md
├── .streamlit/
│   └── config.toml
├── data/
│   └── student-por.csv
└── src/
    ├── config.py
    ├── data_prep.py
    ├── model.py
    ├── explainer.py
    ├── consensus.py
    ├── trust_score.py
    ├── counterfactual.py
    ├── audit_log.py
    └── pdf_report.py
```

## Responsible AI

The Confidence Ledger is intended exclusively for research and educational demonstrations.

- Predictions must never determine a student's ability or potential.
- SHAP explanations describe model behavior rather than causal relationships.
- Counterfactual results do not guarantee improved academic outcomes.
- Historical datasets may contain demographic and socioeconomic biases.
- Real student information should not be entered into the public demonstration.
- The system must not be used for admissions, grading, disciplinary actions or other high-stakes decisions.

Human oversight remains essential.

## Limitations

The dataset originates from two Portuguese secondary schools. Its findings cannot be assumed to generalize to Brunei or other education systems.

The prototype requires further validation, fairness assessment, probability calibration and privacy safeguards before any institutional pilot.

## Development Roadmap

- [x] Dual-model architecture
- [x] Explainable AI integration
- [x] Experimental trust score
- [x] Counterfactual analysis
- [x] Report generation
- [ ] Verified public deployment
- [ ] Comprehensive fairness assessment
- [ ] Probability calibration
- [ ] Southeast Asian dataset validation
- [ ] Institutional pilot and evaluation

## AI-Assisted Development Disclosure

Generative AI was used to assist with code development, debugging, documentation and interface refinement. The project concept and research direction were developed by the author.

## Author

**Waznah binti Haji Mohd Sallehin**

Brunei Darussalam

Undergraduate, History and International Studies  
Universiti Brunei Darussalam

- [GitHub](https://github.com/waznahHMS)
- [Professional Portfolio](https://waznahhms.github.io/waznah-portfolio/)
- [Project Repository](https://github.com/waznahHMS/student-risk-xai)

## Acknowledgments

- UCI Machine Learning Repository
- P. Cortez and A. Silva — Student Performance Dataset, 2008
- SHAP
- scikit-learn
- Streamlit
- AI Innovation Hackathon 2026

---

*The Confidence Ledger — A research prototype exploring transparent and accountable AI in education.*
