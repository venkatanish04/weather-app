import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

SEQ_LENGTH = 7
HIDDEN_SIZE = 16
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
torch.manual_seed(42)
np.random.seed(42)


def _get_pyplot(interactive=False):
    import matplotlib

    if not interactive:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def load_dataset():
    csv_path = (
        Path(__file__).resolve().parent.parent
        / "datasets"
        / "daily-min-temperatures.csv"
    )
    with csv_path.open(newline="", encoding="utf-8") as dataset_file:
        rows = list(csv.DictReader(dataset_file))
    data = np.asarray([float(row["Temp"]) for row in rows], dtype=np.float32)
    print("Dataset:")
    print(rows[:5])
    print("\nTotal records:", len(data))
    return data
def split_data(data):
    split = int(len(data) * 0.8)
    train_data = data[:split]
    test_data = data[split:]
    return train_data, test_data
def create_sequences(data):
    X, y = [], []
    for i in range(len(data) - SEQ_LENGTH):
        X.append(data[i:i + SEQ_LENGTH])
        y.append(data[i + SEQ_LENGTH])
    return np.array(X), np.array(y)
def prepare_tensors(train_data, test_data):
    X_train, y_train = create_sequences(train_data)
    test_input = np.concatenate(
        (train_data[-SEQ_LENGTH:], test_data)
    )
    X_test, y_test = create_sequences(test_input)
    X_train = torch.tensor(
        X_train, dtype=torch.float32
    ).unsqueeze(-1)
    y_train = torch.tensor(
        y_train, dtype=torch.float32
    ).unsqueeze(-1)
    X_test = torch.tensor(
        X_test, dtype=torch.float32
    ).unsqueeze(-1)
    y_test = torch.tensor(
        y_test, dtype=torch.float32
    ).unsqueeze(-1)
    train_dataset = TensorDataset(
        X_train, y_train
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    return train_loader, X_test, y_test
def build_rnn():
    rnn = nn.RNN(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        batch_first=True
    )
    fc = nn.Linear(HIDDEN_SIZE, 1)
    optimizer = torch.optim.Adam(
        list(rnn.parameters()) +
        list(fc.parameters()),
        lr=LEARNING_RATE
    )
    criterion = nn.MSELoss()
    return rnn, fc, optimizer, criterion
def train_model(rnn, fc, optimizer, criterion, train_loader):
    for epoch in range(EPOCHS):
        rnn.train()
        fc.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            output, hidden = rnn(X_batch)
            last_output = output[:, -1, :]
            prediction = fc(last_output)
            loss = criterion(prediction, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )
def evaluate_and_visualize(rnn, fc, X_test, y_test):
    plt = _get_pyplot(interactive=True)
    rnn.eval()
    fc.eval()
    with torch.no_grad():
        output, hidden = rnn(X_test)
        last_output = output[:, -1, :]
        predictions = fc(last_output)
    predictions = predictions.numpy().flatten()
    actual = y_test.numpy().flatten()
    mse = np.mean((actual - predictions) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual - predictions))
    print("\nPerformance Metrics")
    print("-------------------------")
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("MAE :", mae)
    print("\nFirst 10 Predictions:")
    for actual_value, predicted_value in zip(actual[:10], predictions[:10]):
        print(f"Actual: {actual_value:.2f}, Predicted: {predicted_value:.2f}")
    plt.figure(figsize=(12, 5))
    plt.plot(actual, label="Actual Temperature")
    plt.plot(predictions, label="Predicted Temperature")
    plt.xlabel("Days")
    plt.ylabel("Minimum Temperature (°C)")
    plt.title("Simple RNN - Temperature Prediction")
    plt.legend()
    plt.show()
    return predictions, actual
def predict_future_temperature(rnn, fc, recent_data):
    input_data = torch.tensor(
        recent_data[-SEQ_LENGTH:],
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(-1)
    rnn.eval()
    fc.eval()
    with torch.no_grad():
        output, hidden = rnn(input_data)
        last_output = output[:, -1, :]
        prediction = fc(last_output)
    predicted_temp = prediction.item()
    print("\nPredicted Next-Day Temperature:")
    print(f"{predicted_temp:.2f} °C")
    return predicted_temp


def run_rnn(chart_path=None):
    data = load_dataset()
    train_data, test_data = split_data(data)
    train_loader, X_test, y_test = prepare_tensors(train_data, test_data)
    rnn, fc, optimizer, criterion = build_rnn()
    train_model(rnn, fc, optimizer, criterion, train_loader)

    rnn.eval()
    fc.eval()
    with torch.no_grad():
        output, _ = rnn(X_test)
        predictions = fc(output[:, -1, :]).numpy().flatten()
    actual = y_test.numpy().flatten()

    mse = float(np.mean((actual - predictions) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(actual - predictions)))
    next_temperature = predict_future_temperature(rnn, fc, data)

    prediction_rows = [
        {
            "index": index + 1,
            "actual": float(actual_value),
            "predicted": float(predicted_value),
        }
        for index, (actual_value, predicted_value) in enumerate(
            zip(actual[:20], predictions[:20])
        )
    ]

    if chart_path is not None:
        plt = _get_pyplot()
        chart_path = Path(chart_path)
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(16, 7))
        plt.plot(
            actual,
            label="Actual Temperature",
            color="#2f6f62",
            linewidth=1.8,
        )
        plt.plot(
            predictions,
            label="Predicted Temperature",
            color="#d48a57",
            linewidth=1.8,
        )
        plt.xlabel("Test Day", fontsize=14)
        plt.ylabel("Minimum Temperature (°C)", fontsize=14)
        plt.title("Simple RNN - Temperature Prediction", fontsize=17)
        plt.tick_params(axis="both", labelsize=12)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig(chart_path, dpi=180)
        plt.close()

    return {
        "model": "RNN",
        "sequence_length": SEQ_LENGTH,
        "total_records": int(len(data)),
        "train_records": int(len(train_data)),
        "test_records": int(len(test_data)),
        "epochs": EPOCHS,
        "recent_values": [float(value) for value in data[-SEQ_LENGTH:]],
        "next_temperature": float(next_temperature),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "predictions": prediction_rows,
    }


def main():
    data = load_dataset()
    train_data, test_data = split_data(data)
    train_loader, X_test, y_test = prepare_tensors(
        train_data, test_data
    )
    rnn, fc, optimizer, criterion = build_rnn()
    print("\nRNN Model:")
    print(rnn)
    print(fc)
    train_model(
        rnn, fc, optimizer, criterion, train_loader
    )
    predictions, actual = evaluate_and_visualize(
        rnn, fc, X_test, y_test
    )
    predict_future_temperature(
        rnn, fc, data
    )
if __name__ == "__main__":
    main()
