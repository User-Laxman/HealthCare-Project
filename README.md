# HealthCare-Project

## AI-Powered Emergency Triage System

An intelligent patient emergency triage system that leverages machine learning (XGBoost) to prioritize emergency cases in real-time, served via a Flask web API with live Socket.IO communication.

---

## Problem

In healthcare emergencies, rapid and accurate patient triage is critical. Traditional manual triage is slow and prone to human error under high patient loads, risking delayed care for critical patients.

## Solution

This system uses a trained XGBoost classifier to automatically assess patient vitals and clinical data, predict triage urgency levels, and push real-time alerts to healthcare staff through a WebSocket-based dashboard — enabling faster, data-driven emergency decision-making.

### Technical Components

| Term | Description |
|---|---|
| **Flask** | Lightweight Python web framework serving the REST API |
| **Flask-SocketIO** | Enables real-time, bidirectional WebSocket communication between server and clients |
| **XGBoost** | Gradient-boosted tree ensemble model used for triage classification |
| **scikit-learn** | ML utilities for preprocessing, pipelines, and model evaluation |
| **pandas** | Data manipulation and feature engineering |
| **numpy** | Numerical computation for array operations |

---

## Tech Stack

- **Language**: Python 3.11.9
- **Version Manager**: [pyenv](https://github.com/pyenv-win/pyenv-win) (pyenv-win)
- **Package Manager**: pip (with venv)
- **ML Framework**: XGBoost + scikit-learn
- **Web Framework**: Flask + Flask-SocketIO

---

## Setup & Installation

### Prerequisites

- [pyenv-win](https://github.com/pyenv-win/pyenv-win) installed
- PowerShell execution policy set to `RemoteSigned` (for pyenv-win):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force
```

### 1. Install the required Python version

```powershell
pyenv install 3.11.9
```

### 2. Set Python version for this project

```powershell
pyenv local 3.11.9
```

This creates a `.python-version` file pinning Python `3.11.9` to this directory.

### 3. Create a virtual environment

```powershell
python -m venv .venv
```

### 4. Activate the virtual environment

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```powershell
pip install -r requirements.txt
```

### 6. Verify installation

```powershell
pip list
python --version   # Should show Python 3.11.9
```

---

## Running the Application

```powershell
python app.py
```

---

## Project Structure

```
HealthCare-Project/
├── app.py                # Flask application entry point
├── requirements.txt      # Project dependencies
├── .python-version       # pyenv Python version pin (3.11.9)
├── .venv/                # Virtual environment (not committed)
└── README.md
```

---

## Dependencies

See [`requirements.txt`](./requirements.txt) for the full list:

```
flask==3.0.0
flask-socketio==5.3.6
xgboost==2.0.3
scikit-learn==1.3.2
pandas==2.1.4
numpy==1.26.2
```
