# NASA Turbofan Engine Remaining Useful Life (RUL) Prediction

## Project Overview

This project explores the application of machine learning and deep learning techniques to predictive maintenance, using the **NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset.

The NASA C-MAPSS dataset contains simulated engine degradation data collected over successive operating cycles.

The objective is to develop a predictive maintenance approach capable of estimating how many operating cycles an engine has remaining before failure. Such estimates can support condition-based maintenance, improve maintenance planning, and reduce unexpected equipment failures.

The work is structured around all four C-MAPSS subsets (FD001–FD004), with particular attention to the differences in operating conditions and fault modes across the datasets.

Project Status: Ongoing

## Project Objectives

- Explore and understand the characteristics of the NASA C-MAPSS dataset.
- Perform data cleaning, exploratory data analysis, and feature engineering.
- Investigate sensor behaviour and degradation patterns throughout engine lifecycles.
- Develop traditional machine learning and deep learning models for RUL estimation.
- Compare model performance using appropriate regression evaluation metrics.
- Investigate model generalisation across different operating conditions and fault modes.
- Develop reusable preprocessing, modelling, and inference workflows.


## Dataset Description

The project uses the NASA C-MAPSS dataset, which consists of four subsets:

| Dataset | Operating Conditions | Fault Modes |
|---|---|---|
| FD001 | One | One |
| FD002 | Six | One |
| FD003 | One | Two |
| FD004 | Six | Two |

Each dataset contains multivariate time-series observations from simulated turbofan engines.

Each observation contains:

- **Unit ID:** Identifies individual engines.
- **Cycle:** Represents the operating cycle of an engine.
- **Operational settings:** Three operational variables describing engine operating conditions.
- **Sensor measurements:** 21 sensor measurements capturing different aspects of engine operation.
- **RUL:** Remaining Useful Life, calculated from the engine's degradation history for training.

The official test datasets are accompanied by RUL labels that represent the remaining cycles after the last recorded observation for each test engine.

### Data Source

NASA Prognostics Center of Excellence (PCoE) Data Repository:
* [NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

The raw dataset is not included in this repository. Users should obtain the dataset from the NASA repository and place the files in the corresponding training, test, and RUL files in their respective directories under `data/raw/`.
### Dataset Availability

The raw NASA C-MAPSS dataset is not included in this repository. Users are required to obtain the dataset from the [NASA Prognostics Center of Excellence (PCoE) Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

After downloading, extract the dataset and place the corresponding training, test, and RUL files in their respective directories under `data/raw/`.

Refer to the project structure for the expected directory organisation.

## Project Methodology

The project follows an iterative machine learning workflow. The methodology may be refined as additional experiments and datasets are incorporated.

### 1. Data Loading and Understanding
- Load the training, test, and RUL files for each dataset.
- Assign appropriate column names.
- Examine dataset dimensions, data types, missing values, and duplicate observations.
- Understand the structure and characteristics of each subset.

### 2. Exploratory Data Analysis
- Examine the distribution of Remaining Useful Life.
- Investigate sensor distributions and trends across operating cycles.
- Analyse relationships between sensor behaviour and RUL.
- Identify constant, redundant, and highly correlated features.
- Compare degradation patterns across different engines and datasets.

### 3. Data Preprocessing and Feature Engineering

Preprocessing and feature engineering strategies are implemented according to the characteristics of each subset.

Major procedures include:
- Engine-level RUL calculation.
- RUL target capping.
- Handling constant and redundant sensor features.
- Feature selection and correlation analysis.
- Rolling statistical feature extraction.
- Time-series sequence construction.
- Feature scaling and transformation.
- Operating-condition analysis and normalisation where appropriate.


### 4. Model Development

The modelling strategy is structured around two stages, with FD001 serving as the initial comparative experiment and deep learning forming the primary modelling direction for the subsequent datasets.

**FD001: Traditional Machine Learning and Deep Learning**

The FD001 experiment investigates and compares traditional machine learning algorithms and an LSTM network for RUL estimation.

Traditional regression algorithms include:

Linear Regression

Random Forest Regressor

Gradient Boosting Regressor

XGBoost Regressor

Support Vector Regression (SVR)

Rolling statistical features are used to represent recent sensor behaviour for traditional machine learning models, while the LSTM uses sequences of 30 consecutive operating cycles to learn temporal degradation patterns.

The results from this experiment provide a baseline for evaluating the effectiveness of deep learning approaches.



**FD002, FD003 and FD004: Deep Learning Approaches**

For the remaining datasets, the modelling strategy will primarily focus on LSTM-based approaches to capture temporal dependencies in engine degradation.

The existing LSTM workflow will be adapted to accommodate differences in operating conditions and fault modes across the datasets.

Additional deep learning architectures and frameworks may also be explored to investigate alternative approaches to sequential modelling and RUL estimation.

### 5. Model Evaluation

Model performance is assessed using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

Residual analysis is also conducted to investigate prediction errors and identify potential systematic patterns.

The selected model is subsequently evaluated against the official test labels.


### Current Experimental Results: FD001

The initial FD001 experiment compared traditional machine learning algorithms with an LSTM network.

| Model | MAE | RMSE |
|---|---:|---:|
| Linear Regression | 15.52 | 19.27 |
| Random Forest | 13.34 | 18.43 |
| Gradient Boosting | 12.84 | 17.29 |
| XGBoost | 12.36 | 17.21 |
| **LSTM** | **8.57** | **11.85** |

The LSTM achieved the best validation performance among the evaluated models.

### Official FD001 Test Evaluation

The LSTM achieved the best validation performance among the evaluated models and was selected for official test evaluation.

| Metric | Result |
|---|---:|
| MAE | 11.50 |
| RMSE | 15.60 |

These results use the original, uncapped official test RUL labels.

The test evaluation provides an assessment of model performance on engines that were not used during model training or validation.

## Project Structure

```text
NASA_Turbofan_Project/
│
├── FD001/
│   ├── notebooks/
│   │   └── FD001_RUL_Modelling.ipynb
│   │
│   ├── models/
│   ├── visualisations/
│   ├── reports/
│   └── requirements.txt
│
├── FD002_FD004/
│   ├── notebooks/
│   ├── src/
│   │   ├── data/
│   │   ├── preprocessing/
│   │   ├── features/
│   │   ├── models/
│   │   └── inference/
│   │
│   └── artifacts/
│       ├── FD002/
│       ├── FD003/
│       └── FD004/
│
├── data/
│   └── raw/
│       ├── FD001/
│       ├── FD002/
│       ├── FD003/
│       └── FD004/
│
├── README.md
└── .gitignore
```

*Note: The FD002–FD004 structure represents the planned extension of the project.*

## Installation and Environment Setup

### Prerequisites

- Python
- Jupyter Notebook or JupyterLab
- pip package manager

### 1. Clone the Repository

```bash
git clone <repository-url>
```

Navigate into the project directory:

```bash
cd NASA_Turbofan_Project/FD001
```

### 2. Install Dependencies

The FD001 directory contains a `requirements.txt` file specifying the Python packages and versions used in the experiment.

Install the dependencies using:

```bash
pip install -r requirements.txt
```

### 3. Obtain the Dataset

Download the NASA C-MAPSS dataset and place the FD001 training, test, and RUL files in:

```text
NASA_Turbofan_Project/data/raw/FD001/
```

### 4. Run the Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
FD001/notebooks/FD001_RUL_Modelling.ipynb
```

Run the notebook cells sequentially.


## Limitations

- C-MAPSS is a simulated dataset and may not fully represent the complexity of real-world turbofan engine operations.
- Sensor measurements are generated under predefined simulation conditions.
- Model performance may vary across different operating conditions and fault modes.
- The FD001 model has not yet been established as suitable for the other C-MAPSS subsets.

## Future Work

The next stages of the project include:

1. Extend the modelling workflow to FD002, FD003, and FD004.
2. Investigate preprocessing strategies appropriate for different operating conditions and fault modes.
3. Develop reusable data-processing and inference pipelines.
4. Evaluate model generalisation across the different C-MAPSS subsets.
5. Explore deployment possibilities for predictive maintenance applications.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Jupyter Notebook

## Acknowledgements

The dataset used in this project was developed by NASA's Prognostics Center of Excellence (PCoE) for research into prognostics and health management.

## Author

**CHIGOZIE OKONKWO**

Electrical & Electronics Engineer | Data Scientist 
* [LinkedIn](linkedin.com/in/chigozie-okonkwo)