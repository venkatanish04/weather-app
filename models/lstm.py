from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

if __package__:
    from .rnn import (
        EPOCHS,
        HIDDEN_SIZE,
        LEARNING_RATE,
        SEQ_LENGTH,
        _get_pyplot,
        load_dataset,
        predict_future_temperature,
        prepare_tensors,
        split_data,
        train_model,
    )
else:
    from rnn import (
        EPOCHS,
        HIDDEN_SIZE,
        LEARNING_RATE,
        SEQ_LENGTH,
        _get_pyplot,
        load_dataset,
        predict_future_temperature,
        prepare_tensors,
        split_data,
        train_model,
    )


def build_lstm():
    lstm = nn.LSTM(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        batch_first=True,
    )
    fc = nn.Linear(HIDDEN_SIZE, 1)
    optimizer = torch.optim.Adam(
        list(lstm.parameters()) + list(fc.parameters()),
        lr=LEARNING_RATE,
    )
    criterion = nn.MSELoss()
    return lstm, fc, optimizer, criterion


def run_lstm(chart_path=None):
    data = load_dataset()
    train_data, test_data = split_data(data)
    train_loader, X_test, y_test = prepare_tensors(train_data, test_data)
    lstm, fc, optimizer, criterion = build_lstm()
    train_model(lstm, fc, optimizer, criterion, train_loader)

    lstm.eval()
    fc.eval()
    with torch.no_grad():
        output, _ = lstm(X_test)
        predictions = fc(output[:, -1, :]).numpy().flatten()
    actual = y_test.numpy().flatten()

    mse = float(np.mean((actual - predictions) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(actual - predictions)))
    next_temperature = predict_future_temperature(lstm, fc, data)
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
        plt.ylabel("Minimum Temperature (C)", fontsize=14)
        plt.title("LSTM - Temperature Prediction", fontsize=17)
        plt.tick_params(axis="both", labelsize=12)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig(chart_path, dpi=180)
        plt.close()

    return {
        "model": "LSTM",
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
    result = run_lstm()
    print("\nPerformance Metrics")
    print("-------------------------")
    print("MSE :", result["mse"])
    print("RMSE:", result["rmse"])
    print("MAE :", result["mae"])


if __name__ == "__main__":
    main()
