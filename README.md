# VRC-GP: Validity-Repaired Complexity-Aware Genetic Programming for Symbolic Equation Discovery

**Course:** SECT-5311 Selected Topics in AI — Assignment 2 (Topic #06: Symbolic Equation Discovery)  
**Institution:** Addis Ababa University  
**Instructor:** Dr. Beakal Gizachew (`beakal.gizachew@aau.edu.et`)  
**Group:** Group 04  
**Repository:** [https://github.com/SITE-CTBE-AAU/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard](https://github.com/SITE-CTBE-AAU/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard)

---

## Group 04 Roster & Contribution Matrix

| Name | Student ID | Phase 1 Contribution | Phase 2/3 Contribution |
|---|---|---|---|
| Betsinat Amare | UGR/8102/15 | Literature search & paper identification | Collaborative implementation, Colab execution & paper assembly |
| Fenet Abilu | UGR/5813/15 | PRISMA 2020 methodology, screening, selection & document preparation | Collaborative implementation, Colab execution & paper assembly |
| Sumeya Ibrahim | UGR/6702/15 | Definition & analysis of desirable properties (P1–P5) | Collaborative implementation, Colab execution & paper assembly |
| Dawit Mekonnen | UGR/3391/13 | Review & classification of selected studies | Collaborative implementation, Colab execution & paper assembly |
| Habtewold Degfie | UGR/9739/15 | Comparative analysis, research gaps & proposed contribution | Collaborative implementation, Colab execution & paper assembly |
| Biruk Seyoum | UGR/8267/15 | Reference organization | Collaborative implementation, Colab execution & paper assembly |

---

## Desirable Properties (P1–P5)

- **P1 — Derivative-Free Tree Search:** Searches discrete expression structures without using gradients on the structure.
- **P2 — Complexity-Aware Objective:** Explicitly optimizes both prediction accuracy (scale-invariant NRMSE) and expression complexity inside the objective/fitness function.
- **P3 — Constraint and Validity Repair:** Explicitly detects and structurally modifies/repairs invalid candidate expressions in-place (penalty/rejection alone is not considered repair).
- **P4 — Numerical Constant Optimization:** Refines numerical constants inside candidate mathematical expressions (selective Nelder-Mead during evolution + Powell/Nelder-Mead final polish).
- **P5 — From-Scratch Implementation:** Core search engine and principal operators implemented from scratch in Python/NumPy/SciPy without external metaheuristic or symbolic-regression frameworks (`PySR` is isolated strictly in `experiments/run_pysr.py` as an external benchmark baseline).

---

## Repository Structure (Stage 1)

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── splits/
│   │   └── feynman/
│   │       ├── I.12.1/
│   │       ├── I.14.3/
│   │       ├── I.14.4/
│   │       ├── I.39.1/
│   │       ├── II.3.24/
│   │       └── II.38.14/
│   └── evaluation/
│       └── feynman/
│           └── ground_truth.json
├── experiments/
│   └── prepare_feynman_data.py
└── tests/
    └── test_stage1_data.py
```

---

## Local Verification Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Generate deterministic Feynman datasets (seed=42) and ground-truth metadata
python3 experiments/prepare_feynman_data.py

# Run Stage 1 data integrity and ground-truth verification tests
pytest -v tests/test_stage1_data.py
```

---

## Google Colab Execution Note

To run this repository in Google Colab:
1. Clone the repository and navigate into the project directory:
   ```bash
   !git clone https://github.com/SITE-CTBE-AAU/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard.git
   %cd ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard
   ```
2. Install the core dependencies:
   ```bash
   !pip install -q -r requirements.txt
   ```
3. Generate or verify the Stage 1 Feynman splits and run the verification suite:
   ```bash
   !python3 experiments/prepare_feynman_data.py && pytest -v tests/test_stage1_data.py
   ```
