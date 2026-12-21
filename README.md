# Model dashboard

The React app provides **Perceptron** (AND and OR) and **Neural Networks**
(MLP XOR, ANN, ResNet, ConvNext, EfficientNet, CNN, LSTM, and GRU). The Image
Prediction page uses the same model names for image classification.
The weather classifiers use the local multi-class weather
dataset. Their result pages show training loss and accuracy graphs, a
confusion-matrix heatmap, test accuracy, a per-class classification report,
and sample predictions with their actual and predicted weather classes.

Install the Python dependencies and start Flask:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m models.app
```

In another terminal, start the React app:

```powershell
npm run dev
```

Select a model under its sidebar dropdown. Vite forwards API requests to Flask
on port 5000. Vision model selections train the classifier head on demand;
pretrained weights are used for their backbones. Generated model graphs and
ANN test-image examples are saved in `static/charts/` when their result pages
are loaded.

The LSTM and GRU classifiers treat each image row as a sequence step. They can
be launched from the frontend or run directly with `python -m models.lstm` or
`python -m models.gru`.

The **Image Prediction** page accepts JPG, JPEG, and PNG images up to 10 MB.
Choose from ANN, CNN, ResNet, EfficientNet, ConvNext, LSTM, or GRU to classify
the upload into one of the dataset's weather categories.
