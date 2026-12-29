# Edge-Enabled IoMT Heart Disease Detection Using Federated Learning

An Edge-Enabled Internet of Medical Things (IoMT) system that leverages Federated Learning to predict heart disease while preserving patient data privacy. The system enables multiple distributed healthcare clients to collaboratively train a global machine learning model without sharing their raw medical datasets.

## Project Overview

Heart disease is one of the major global health challenges, making early detection and prediction essential.

Traditional machine learning approaches require collecting medical data from different healthcare institutions at a centralized location, creating potential privacy and security concerns.

This project addresses these challenges by implementing a **Federated Learning-based Heart Disease Detection System** using the Federated Averaging (FedAvg) algorithm.

Multiple simulated healthcare clients independently train local models using their respective datasets. Instead of transferring sensitive patient information, only trained model weights are shared with a central federated server, which aggregates them to improve the global prediction model.

A web-based dashboard provides visualization of federated training, client performance, global model accuracy and prediction results.

## Project Objectives

- Develop a privacy-preserving heart disease prediction system.
- Implement Federated Learning across multiple distributed clients.
- Apply the Federated Averaging (FedAvg) algorithm for model aggregation.
- Avoid transferring raw patient data between clients and the central server.
- Provide a web-based interface for monitoring training performance.
- Enable heart disease risk prediction using clinical parameters.

## System Architecture

The proposed architecture consists of three major components:

1. **Client Devices:** Simulated healthcare institutions that maintain local datasets and independently train machine learning models.
2. **Federated Server:** Collects model weights from participating clients and aggregates them using FedAvg to generate an improved global model.
3. **Web Application:** Provides dashboards for monitoring training rounds, model performance and heart disease predictions.

### Federated Learning Workflow

```text
       Client 1          Client 2          Client 3
          |                 |                 |
     Local Dataset     Local Dataset     Local Dataset
          |                 |                 |
     Local Training    Local Training    Local Training
          |                 |                 |
     Model Weights     Model Weights     Model Weights
          |                 |                 |
          +-----------------+-----------------+
                            |
                     Federated Server
                            |
                     FedAvg Algorithm
                            |
                     Global Model
                            |
                Distribute Global Weights
                            |
                  Multiple Training Rounds
                            |
                   Final Global Model
                            |
                  Heart Disease Prediction
                            |
                     Web Dashboard
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend and machine learning logic |
| PyTorch | Neural network development and training |
| FastAPI | Federated server REST API |
| Next.js | Frontend application |
| React.js | User interface development |
| Kaggle Heart Disease Dataset | Medical dataset for model training |
| Federated Averaging (FedAvg) | Global model aggregation |

## Methodology

The system follows a distributed Federated Learning approach.

### 1. Client Initialization
- Three simulated healthcare clients are initialized.
- Each client maintains its own local dataset.
- A copy of the global model is distributed to participating clients.

### 2. Local Model Training
- Each client trains its local neural network using its own dataset.
- Local training is performed independently.
- Raw patient data remains within the respective client.

### 3. Model Weight Transmission
- Clients send their updated model weights to the federated server.
- Only model parameters are transmitted instead of raw medical records.

### 4. Federated Aggregation
- The server aggregates the received model weights using Federated Averaging.
- The aggregated weights are used to update the global model.

The FedAvg algorithm is represented as:

**W(global) = Σ (nᵢ / n) × Wᵢ**

Where:

- W(global) = Aggregated global model weights.
- Wᵢ = Model weights received from client i.
- nᵢ = Number of training samples at client i.
- n = Total number of training samples across all clients.

### 5. Global Model Updates
- The updated global model is distributed back to participating clients.
- The process continues across multiple communication rounds.
- The final global model is used for heart disease risk prediction.

## Experimental Results

The federated learning system was evaluated using three simulated clients across five training rounds.

### Global Model Performance

| Training Round | Global Accuracy | Training Loss |
|---|---:|---:|
| Round 1 | 52.7% | 0.6913 |
| Round 2 | 77.6% | 0.6681 |
| Round 3 | 81.9% | 0.6450 |
| Round 4 | 82.7% | 0.6165 |
| Round 5 | 83.1% | 0.6003 |

### Key Observations

- Achieved a final global model accuracy of **83.1%**.
- Global accuracy improved from 52.7% to 83.1% over five training rounds.
- Training loss decreased from 0.6913 to 0.6003.
- Three distributed clients participated in federated training.
- Client datasets remained local throughout the training process.
- The global model was used for heart disease risk prediction.

## Heart Disease Prediction

The final global model accepts clinical parameters through the web application to generate a binary heart disease risk prediction.

The input parameters include:

- Age
- Sex
- Resting blood pressure
- Serum cholesterol level
- Maximum heart rate achieved
- Chest pain type
- ECG results

The prediction is generated using the aggregated global model.

## Privacy and Security

One of the primary objectives of this project is protecting sensitive medical information.

The implemented federated learning approach:

- Keeps raw patient datasets on individual client devices.
- Shares model weights instead of raw patient records.
- Enables collaborative model training across distributed clients.
- Reduces the need for centralized medical data collection.

**Note:** Federated Learning reduces direct raw-data sharing but does not independently guarantee complete privacy or regulatory compliance. Additional security mechanisms such as differential privacy and secure aggregation can further strengthen the system.

## Future Enhancements

- Integration with real-time IoMT wearable devices.
- Implementation of differential privacy techniques.
- Secure aggregation protocols for additional data protection.
- Deployment across actual healthcare institutions.
- Support for additional distributed healthcare clients.
- Improvements in model accuracy and prediction performance.

## Contributor

Developed as an academic project at **Anurag University, Department of Computer Science and Engineering**.

- Mogal Khaja Irfan Ali Baig

## Project Documentation

The project report provides detailed information about the system architecture, proposed methodology, implementation, experimental evaluation and results.

## Acknowledgements

We acknowledge the researchers and developers whose work on Federated Learning, PyTorch and privacy-preserving healthcare applications contributed to the development of this project.

---

**Disclaimer:** This project is developed for academic and research purposes. Its predictions are not intended to replace professional medical diagnosis or clinical decision-making.
