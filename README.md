# Network Intrusion Detection and Comparative Analysis Using Ensemble Machine Learning and Feature Selection



## Overview



This project implements a Network Intrusion Detection System (NIDS) using machine learning, ensemble learning, and feature selection techniques.



The system analyses network traffic data and predicts whether network activity is benign or malicious. It also provides comparative analysis of machine learning models and feature selection methods through a web-based interface.



The implementation is based on the research paper:



*Network Intrusion Detection and Comparative Analysis using Ensemble Machine Learning and Feature Selection* (IEEE Transactions on Network and Service Management, 2022).



## Technologies Used



- **Programming Language:** Python

- **Machine Learning:** Scikit-learn

- **Data Processing:** Pandas, NumPy, SciPy

- **Model Serialization:** Joblib

- **Backend:** FastAPI, Uvicorn

- **Frontend:** React, Vite, JavaScript

- **Visualization:** Recharts, Matplotlib, Seaborn



## Project Structure



```text

network_intrusion_detection/

│

├── data/

│   ├── processed/

│   └── verification/

│

├── docs/

├── frontend/

│   ├── public/

│   ├── src/

│   ├── package.json

│   └── package-lock.json

│

├── models/

│   └── experiment_200k/

│

├── reports/

├── results/

│   └── experiment_200k/

│

├── src/

│   ├── api/

│   ├── preprocessing/

│   ├── feature_selection/

│   ├── models/

│   ├── evaluation/

│   └── pipeline/

│

├── tests/

├── requirements.txt

└── README.md

```



## Requirements



Install the following before running the project:



- Python 3.12

- Node.js and npm

- Git



## Setup and Installation



### 1. Clone the repository



```bash

git clone https://github.com/poonampujitha/NIDS-using_ensemble_ml_and_feature_selection.git

cd network_intrusion_detection

```



### 2. Set up the Python environment



```bash

python -m venv venv

```



Activate the virtual environment on Windows PowerShell:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



Install the Python dependencies:



```bash

python -m pip install -r requirements.txt

```



### 3. Start the backend



From the project root, run:



```bash

python -m uvicorn src.api.main:app --reload

```



The backend will be available at:



`http://127.0.0.1:8000`



API documentation:



`http://127.0.0.1:8000/docs`



### 4. Set up and start the frontend



Open another terminal and navigate to the frontend directory:



```bash

cd frontend

npm ci

npm run dev

```



Open the local URL displayed by Vite in your browser.



## Trained Models and Datasets



This repository includes the existing trained model artifacts and experiment results required to run the application.



**Retraining is not required** to use the existing prediction and analysis functionality.



The original raw datasets are excluded from this GitHub repository to reduce its size.



Users who want to reproduce the experiments or train models again must obtain the required datasets separately and place them in the appropriate `data/raw/` directories.



## Running Tests



From the project root, activate the Python virtual environment and run:



```bash

python -m pytest

```



## Important Notes



- Keep the backend running while using the frontend.

- The frontend communicates with the backend API.

- Existing trained models and experiment results are included in the repository.

- Raw datasets, Python virtual environments, Node.js dependencies, and generated frontend build files are excluded from version control.



