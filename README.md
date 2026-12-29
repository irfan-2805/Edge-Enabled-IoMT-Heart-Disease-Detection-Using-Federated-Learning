# Edge-Enabled IoMT Heart Disease Detection

A complete MVP demonstrating **Federated Learning** for privacy-preserving heart disease prediction using the UCI Heart Disease dataset.

## 🌟 Features

- **🔒 Privacy-Preserving**: No central database - patient data stays on edge devices
- **🤖 Federated Learning**: Flower-based FL with FedAvg aggregation
- **🧠 AI Suggestions**: Groq-powered health recommendations
- **📊 Real-time Visualization**: Live training metrics with WebSocket updates
- **🎨 Modern UI**: Next.js + Tailwind CSS with elegant design

## 📋 Prerequisites

- Python 3.10+
- Node.js 18+
- Groq API Key (optional, for AI suggestions)

## 🚀 Quick Start

### 1. Install Dependencies

```powershell
# Clone and navigate
cd c:\Users\siddi\Videos\IOMT

# Install Python dependencies
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Install frontend dependencies
cd frontend
npm install
npm run dev
```

### 2. Download Dataset

Download the [UCI Heart Disease Cleveland dataset](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci) and save `heart.csv` to:
```
dataset/heart.csv
```

Then split the dataset:
```powershell
python dataset/split_dataset.py
```

### 3. Configure Environment (Optional)

For AI health suggestions, create `.env` file:
```powershell
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 4. Start All Services (6 Terminals)

| Terminal | Command | Description |
|----------|---------|-------------|
| 1 | `python server/server.py` | FL Server (port 8080) |
| 2 | `python clients/client.py --client_id C001` | Client 1 |
| 3 | `python clients/client.py --client_id C002` | Client 2 |
| 4 | `python clients/client.py --client_id C003` | Client 3 |
| 5 | `uvicorn backend.main:app --reload --port 8000` | FastAPI Backend |
| 6 | `cd frontend && npm run dev` | Next.js Frontend |

### 5. Open Browser

- **Home**: http://localhost:3000
- **Simulation**: http://localhost:3000/simulation
- **Prediction**: http://localhost:3000/prediction
- **API Docs**: http://localhost:8000/docs

## 📂 Project Structure

```
IOMT/
├── server/
│   ├── model.py          # PyTorch neural network
│   ├── server.py         # Flower FL server
│   ├── aggregation.py    # FedAvg implementation
│   └── global_model/     # Trained model storage
│
├── clients/
│   ├── client.py         # Flower FL client
│   ├── C001/local_data.csv
│   ├── C002/local_data.csv
│   └── C003/local_data.csv
│
├── dataset/
│   ├── heart.csv         # Original dataset
│   └── split_dataset.py  # Dataset splitter
│
├── backend/
│   ├── main.py           # FastAPI app
│   ├── load_model.py     # Model loader
│   └── groq_service.py   # AI suggestions
│
├── frontend/
│   └── src/app/
│       ├── page.tsx              # Home
│       ├── simulation/page.tsx   # Training dashboard
│       ├── prediction/page.tsx   # Risk prediction
│       └── components/           # UI components
│
└── requirements.txt
```

## 🔄 How It Works

1. **Server starts** with random model weights (fresh each time)
2. **Clients connect** and receive global weights
3. **Local training** on each client's private dataset
4. **Weights aggregation** using FedAvg
5. **Repeat** for 5 rounds with 30s delays
6. **Prediction** using the trained global model

## 🔐 Privacy Statement

> Raw patient data remains stored locally on edge devices. Only model parameters are shared during federated training.

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Heart disease prediction |
| `/metrics` | GET | Current training metrics |
| `/metrics/history` | GET | All rounds history |
| `/suggestions` | POST | AI health suggestions |
| `/client-suggestions` | POST | Client training insights |
| `/ws` | WebSocket | Real-time updates |

## 🛠 Tech Stack

- **Backend**: PyTorch, Flower, FastAPI, Groq
- **Frontend**: Next.js 15, React, Tailwind CSS, Recharts
- **Data**: UCI Heart Disease Dataset (Kaggle)

## 📝 License

MIT License - Educational/Research Use
