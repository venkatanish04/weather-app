import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from 'react'
import './App.css'

type PredictionModel =
  | 'ann'
  | 'cnn'
  | 'resnet18'
  | 'efficientnet'
  | 'convnext'

type ModelSelection =
  | 'and'
  | 'or'
  | 'mlp-xor'
  | 'ann'
  | 'resnet18'
  | 'convnext'
  | 'efficientnet'
  | 'cnn'
  | 'lstm'
  | 'gru'
  | 'rnn'

type ImagePredictionResult = {
  model: string
  predicted_class: string
  confidence: number
  probabilities: {
    class_name: string
    probability: number
  }[]
}

const predictionModels: {
  id: PredictionModel
  name: string
  shortName: string
  inputSize: string
  description: string
  preprocessing: string
}[] = [
  {
    id: 'ann',
    name: 'ANN',
    shortName: 'A',
    inputSize: '64 × 64',
    description: 'Fully connected neural network',
    preprocessing: 'Scaled to [-1, 1]',
  },
  {
    id: 'cnn',
    name: 'CNN',
    shortName: 'C',
    inputSize: '64 × 64',
    description: 'Convolutional weather classifier',
    preprocessing: 'Scaled to [-1, 1]',
  },
  {
    id: 'resnet18',
    name: 'ResNet',
    shortName: 'R',
    inputSize: '224 × 224',
    description: 'Residual transfer-learning model',
    preprocessing: 'ImageNet normalization',
  },
  {
    id: 'efficientnet',
    name: 'EfficientNet',
    shortName: 'E',
    inputSize: '224 × 224',
    description: 'Efficient transfer-learning model',
    preprocessing: 'ImageNet normalization',
  },
  {
    id: 'convnext',
    name: 'ConvNext',
    shortName: 'N',
    inputSize: '224 × 224',
    description: 'Modern convolutional model',
    preprocessing: 'ImageNet normalization',
  },
]

const weatherClasses = ['Cloudy', 'Rain', 'Shine', 'Sunrise']

type OperationRow = {
  x1: number
  x2: number
  output: number
}

type OperationResult = {
  operation: string
  rows: OperationRow[]
  chart_url: string
}

type XorRow = {
  x1: number
  x2: number
  expected: number
  predicted: number
}

type XorResult = {
  model: string
  accuracy: number
  rows: XorRow[]
  chart_url: string
}

type AnnEpoch = {
  epoch: number
  loss: number
  accuracy: number
}

type AnnImagePrediction = {
  image_url: string
  filename: string
  actual: string
  predicted: string
  correct: boolean
}

type ClassMetrics = {
  precision: number
  recall: number
  'f1-score': number
  support: number
}

type ClassificationSummary = {
  classes: string[]
  confusion_matrix: number[][]
  classification_report: Record<string, ClassMetrics | number>
}

type AnnResult = ClassificationSummary & {
  model: string
  train_samples: number
  test_samples: number
  test_accuracy: number
  epochs: AnnEpoch[]
  sample_predictions: AnnImagePrediction[]
  chart_urls: {
    loss: string
    accuracy: string
    confusion_matrix: string
  }
}

type VisionModelResult = ClassificationSummary & {
  model: string
  train_samples: number
  test_samples: number
  epochs: number
  test_accuracy: number
  sample_predictions: AnnImagePrediction[]
  chart_urls: {
    loss: string
    accuracy: string
    confusion_matrix: string
  }
}

type RnnPredictionRow = {
  index: number
  actual: number
  predicted: number
}

type TemperatureForecastResult = {
  model: string
  sequence_length: number
  total_records: number
  train_records: number
  test_records: number
  epochs: number
  recent_values: number[]
  next_temperature: number
  mse: number
  rmse: number
  mae: number
  predictions: RnnPredictionRow[]
  chart_url: string
}

type ModelResult =
  | { kind: 'operation'; data: OperationResult }
  | { kind: 'xor'; data: XorResult }
  | { kind: 'ann'; data: AnnResult }
  | { kind: 'vision'; data: VisionModelResult }
  | { kind: 'forecast'; data: TemperatureForecastResult }

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isImagePredictionResult(
  value: unknown,
): value is ImagePredictionResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    typeof value.predicted_class === 'string' &&
    typeof value.confidence === 'number' &&
    Array.isArray(value.probabilities) &&
    value.probabilities.every(
      (item: unknown) =>
        isRecord(item) &&
        typeof item.class_name === 'string' &&
        typeof item.probability === 'number',
    )
  )
}

function isOperationResult(value: unknown): value is OperationResult {
  return (
    isRecord(value) &&
    typeof value.operation === 'string' &&
    typeof value.chart_url === 'string' &&
    Array.isArray(value.rows) &&
    value.rows.every(
      (row: unknown) =>
        isRecord(row) &&
        typeof row.x1 === 'number' &&
        typeof row.x2 === 'number' &&
        typeof row.output === 'number',
    )
  )
}

function isXorResult(value: unknown): value is XorResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    typeof value.accuracy === 'number' &&
    typeof value.chart_url === 'string' &&
    Array.isArray(value.rows) &&
    value.rows.every(
      (row: unknown) =>
        isRecord(row) &&
        typeof row.x1 === 'number' &&
        typeof row.x2 === 'number' &&
        typeof row.expected === 'number' &&
        typeof row.predicted === 'number',
    )
  )
}

function isClassMetrics(value: unknown): value is ClassMetrics {
  return (
    isRecord(value) &&
    typeof value.precision === 'number' &&
    typeof value.recall === 'number' &&
    typeof value['f1-score'] === 'number' &&
    typeof value.support === 'number'
  )
}

function isAnnResult(value: unknown): value is AnnResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    Array.isArray(value.classes) &&
    value.classes.every((name: unknown) => typeof name === 'string') &&
    typeof value.train_samples === 'number' &&
    typeof value.test_samples === 'number' &&
    typeof value.test_accuracy === 'number' &&
    Array.isArray(value.epochs) &&
    value.epochs.every(
      (epoch: unknown) =>
        isRecord(epoch) &&
        typeof epoch.epoch === 'number' &&
        typeof epoch.loss === 'number' &&
        typeof epoch.accuracy === 'number',
    ) &&
    Array.isArray(value.confusion_matrix) &&
    value.confusion_matrix.every(
      (row: unknown) =>
        Array.isArray(row) && row.every((cell: unknown) => typeof cell === 'number'),
    ) &&
    isRecord(value.classification_report) &&
    Object.values(value.classification_report).every(
      (metrics: unknown) =>
        typeof metrics === 'number' || isClassMetrics(metrics),
    ) &&
    isRecord(value.chart_urls) &&
    typeof value.chart_urls.loss === 'string' &&
    typeof value.chart_urls.accuracy === 'string' &&
    typeof value.chart_urls.confusion_matrix === 'string' &&
    Array.isArray(value.sample_predictions) &&
    value.sample_predictions.every(
      (sample: unknown) =>
        isRecord(sample) &&
        typeof sample.image_url === 'string' &&
        typeof sample.filename === 'string' &&
        typeof sample.actual === 'string' &&
        typeof sample.predicted === 'string' &&
        typeof sample.correct === 'boolean',
    )
  )
}

function isVisionModelResult(value: unknown): value is VisionModelResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    Array.isArray(value.classes) &&
    value.classes.every((name: unknown) => typeof name === 'string') &&
    typeof value.train_samples === 'number' &&
    typeof value.test_samples === 'number' &&
    typeof value.epochs === 'number' &&
    typeof value.test_accuracy === 'number' &&
    Array.isArray(value.sample_predictions) &&
    value.sample_predictions.every(
      (sample: unknown) =>
        isRecord(sample) &&
        typeof sample.image_url === 'string' &&
        typeof sample.filename === 'string' &&
        typeof sample.actual === 'string' &&
        typeof sample.predicted === 'string' &&
        typeof sample.correct === 'boolean',
    ) &&
    isRecord(value.chart_urls) &&
    typeof value.chart_urls.loss === 'string' &&
    typeof value.chart_urls.accuracy === 'string' &&
    typeof value.chart_urls.confusion_matrix === 'string' &&
    Array.isArray(value.confusion_matrix) &&
    value.confusion_matrix.every(
      (row: unknown) =>
        Array.isArray(row) && row.every((cell: unknown) => typeof cell === 'number'),
    ) &&
    isRecord(value.classification_report) &&
    Object.values(value.classification_report).every(
      (metrics: unknown) =>
        typeof metrics === 'number' || isClassMetrics(metrics),
    )
  )
}

function isTemperatureForecastResult(
  value: unknown,
): value is TemperatureForecastResult {
  return (
    isRecord(value) &&
    typeof value.model === 'string' &&
    typeof value.sequence_length === 'number' &&
    typeof value.total_records === 'number' &&
    typeof value.train_records === 'number' &&
    typeof value.test_records === 'number' &&
    typeof value.epochs === 'number' &&
    Array.isArray(value.recent_values) &&
    value.recent_values.every((item: unknown) => typeof item === 'number') &&
    typeof value.next_temperature === 'number' &&
    typeof value.mse === 'number' &&
    typeof value.rmse === 'number' &&
    typeof value.mae === 'number' &&
    typeof value.chart_url === 'string' &&
    Array.isArray(value.predictions) &&
    value.predictions.every(
    (row: unknown) =>
      isRecord(row) &&
      typeof row.index === 'number' &&
      typeof row.actual === 'number' &&
      typeof row.predicted === 'number',
    )
  )
}

type ClassificationPanelsProps = {
  classes: string[]
  confusionMatrix: number[][]
  classificationReport: Record<string, ClassMetrics | number>
}

function ClassificationPanels({
  classes,
  confusionMatrix,
  classificationReport,
}: ClassificationPanelsProps) {
  return (
    <>
      <section className="result-panel">
        <div className="result-panel-heading">
          <h2>Weather classes</h2>
          <span>{classes.length} categories</span>
        </div>
        <div className="ann-class-list">
          {classes.map((name) => (
            <span className="ann-class-tag" key={name}>
              {name}
            </span>
          ))}
        </div>
      </section>

      <section className="result-panel">
        <div className="result-panel-heading">
          <h2>Confusion matrix</h2>
          <span>Rows: actual · Columns: predicted</span>
        </div>
        <table className="result-table">
          <thead>
            <tr>
              <th scope="col">Actual</th>
              {classes.map((name) => (
                <th key={name} scope="col">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {confusionMatrix.map((row, index) => (
              <tr key={classes[index]}>
                <th scope="row">{classes[index]}</th>
                {row.map((count, columnIndex) => (
                  <td key={`${index}-${columnIndex}`}>{count}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="result-panel">
        <div className="result-panel-heading">
          <h2>Classification report</h2>
          <span>Test set</span>
        </div>
        <table className="result-table">
          <thead>
            <tr>
              <th scope="col">Class</th>
              <th scope="col">Precision</th>
              <th scope="col">Recall</th>
              <th scope="col">F1 score</th>
              <th scope="col">Support</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(classificationReport)
              .filter(
                (entry): entry is [string, ClassMetrics] =>
                  isClassMetrics(entry[1]),
              )
              .map(([name, metrics]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{metrics.precision.toFixed(3)}</td>
                  <td>{metrics.recall.toFixed(3)}</td>
                  <td>{metrics['f1-score'].toFixed(3)}</td>
                  <td>{metrics.support}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </section>
    </>
  )
}

type LineChartProps = {
  title: string
  imageUrl: string
}

function LineChart({ title, imageUrl }: LineChartProps) {
  return (
    <article className="chart-card">
      <h3>{title}</h3>
      <img alt={`${title} graph`} className="generated-chart-image" src={imageUrl} />
    </article>
  )
}

function TestImagePredictions({
  samples,
}: {
  samples: AnnImagePrediction[]
}) {
  return (
    <section className="result-panel ann-images-panel">
      <div className="result-panel-heading">
        <h2>Test image predictions</h2>
        <span>Examples from the held-out dataset</span>
      </div>
      <div className="ann-image-grid">
        {samples.map((sample) => (
          <article className="ann-image-card" key={sample.image_url}>
            <img
              alt={`${sample.actual} weather example, predicted ${sample.predicted}`}
              loading="lazy"
              src={sample.image_url}
            />
            <div className="ann-image-caption">
              <span>{sample.filename}</span>
              <strong
                className={
                  sample.correct
                    ? 'prediction-correct'
                    : 'prediction-incorrect'
                }
              >
                {sample.correct ? 'Correct' : 'Incorrect'}
              </strong>
            </div>
            <p>
              Actual: {sample.actual}
              <br />
              Predicted: {sample.predicted}
            </p>
          </article>
        ))}
      </div>
    </section>
  )
}

function XorPlot({ chartUrl }: { chartUrl: string }) {
  return (
    <img
      alt="XOR input plot showing expected classes and model predictions"
      className="generated-chart-image xor-chart-image"
      src={chartUrl}
    />
  )
}

function OperationPlot({
  operation,
  chartUrl,
}: {
  operation: string
  chartUrl: string
}) {
  return (
    <img
      alt={`${operation} perceptron plot showing binary inputs and decision boundary`}
      className="generated-chart-image xor-chart-image"
      src={chartUrl}
    />
  )
}

const modelNames: Record<ModelSelection, string> = {
  and: 'AND',
  or: 'OR',
  'mlp-xor': 'MLP XOR',
  ann: 'ANN',
  resnet18: 'ResNet',
  convnext: 'ConvNext',
  efficientnet: 'EfficientNet',
  cnn: 'CNN',
  lstm: 'LSTM',
  gru: 'GRU',
  rnn: 'RNN',
}

const modelCategories: Record<ModelSelection, string> = {
  and: 'Perceptron',
  or: 'Perceptron',
  'mlp-xor': 'Perceptron',
  ann: 'Neural Networks',
  resnet18: 'Neural Networks',
  convnext: 'Neural Networks',
  efficientnet: 'Neural Networks',
  cnn: 'Neural Networks',
  lstm: 'Sequential Models',
  gru: 'Sequential Models',
  rnn: 'Sequential Models',
}

const modelSelections: ModelSelection[] = [
  'and',
  'or',
  'mlp-xor',
  'ann',
  'resnet18',
  'convnext',
  'efficientnet',
  'cnn',
  'rnn',
  'lstm',
  'gru',
]

const totalWeatherImages = 1125

const weatherStats = [
  {
    id: 'total',
    label: 'Total Images',
    count: totalWeatherImages,
    footnote: 'Across 4 weather classes',
  },
  { id: 'cloudy', label: 'Cloudy', count: 300, footnote: 'labeled images' },
  { id: 'rain', label: 'Rain', count: 215, footnote: 'labeled images' },
  { id: 'shine', label: 'Shine', count: 253, footnote: 'labeled images' },
  { id: 'sunrise', label: 'Sunrise', count: 357, footnote: 'labeled images' },
] as const

type WeatherStatId = (typeof weatherStats)[number]['id']

type SidebarIconName = 'home' | 'image' | 'logic' | 'network' | 'sequence'

function SidebarIcon({ name }: { name: SidebarIconName }) {
  return (
    <svg
      aria-hidden="true"
      className="sidebar-icon"
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.7"
      viewBox="0 0 24 24"
    >
      {name === 'home' && (
        <path d="m3.5 10 8.5-7 8.5 7v9.5a1 1 0 0 1-1 1h-5.5v-6h-4v6H4.5a1 1 0 0 1-1-1z" />
      )}
      {name === 'image' && (
        <>
          <rect height="16" rx="2" width="18" x="3" y="4" />
          <circle cx="8.5" cy="9" r="1.5" />
          <path d="m4 17 5-5 3.5 3.5 2.5-2.5 5 5" />
        </>
      )}
      {name === 'logic' && (
        <>
          <circle cx="6" cy="12" r="2" />
          <circle cx="18" cy="6" r="2" />
          <circle cx="18" cy="18" r="2" />
          <path d="m8 11 8-4M8 13l8 4" />
        </>
      )}
      {name === 'network' && (
        <>
          <circle cx="12" cy="5" r="2" />
          <circle cx="5" cy="18" r="2" />
          <circle cx="12" cy="18" r="2" />
          <circle cx="19" cy="18" r="2" />
          <path d="m11 7-5 9m7-9 5 9m-6-9v7" />
        </>
      )}
      {name === 'sequence' && (
        <>
          <path d="M4 12h15m-4-4 4 4-4 4" />
          <circle cx="5" cy="6" r="1.5" />
          <circle cx="5" cy="18" r="1.5" />
        </>
      )}
    </svg>
  )
}

function App() {
  const [isModelOpen, setIsModelOpen] = useState(false)
  const [isNeuralNetworksOpen, setIsNeuralNetworksOpen] = useState(false)
  const [isSequentialModelsOpen, setIsSequentialModelsOpen] = useState(false)
  const [selectedModel, setSelectedModel] = useState<ModelSelection | null>(
    null,
  )
  const [isImagePredictionSelected, setIsImagePredictionSelected] =
    useState(false)
  const [selectedWeatherStat, setSelectedWeatherStat] =
    useState<WeatherStatId | null>(null)
  const [predictionModel, setPredictionModel] =
    useState<PredictionModel>('cnn')
  const [selectedImage, setSelectedImage] = useState<File | null>(null)
  const [imagePrediction, setImagePrediction] =
    useState<ImagePredictionResult | null>(null)
  const [isPredicting, setIsPredicting] = useState(false)
  const [predictionError, setPredictionError] = useState<string | null>(null)
  const imageInputRef = useRef<HTMLInputElement>(null)
  const imagePreviewRef = useRef<string | null>(null)
  const modelTestRequestId = useRef(0)
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null)
  const [result, setResult] = useState<ModelResult | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(
    () => () => {
      if (imagePreviewRef.current) {
        URL.revokeObjectURL(imagePreviewRef.current)
      }
    },
    [],
  )

  function updateImagePreview(file: File | null) {
    if (imagePreviewRef.current) {
      URL.revokeObjectURL(imagePreviewRef.current)
    }
    imagePreviewRef.current = file ? URL.createObjectURL(file) : null
    setImagePreviewUrl(imagePreviewRef.current)
  }

  function selectModel(model: ModelSelection) {
    modelTestRequestId.current += 1
    setIsImagePredictionSelected(false)
    setSelectedModel(model)
    setResult(null)
    setError(null)
    setIsLoading(false)
  }

  async function testModel(model: ModelSelection) {
    const requestId = ++modelTestRequestId.current
    setIsLoading(true)
    setError(null)

    try {
      const endpoints: Record<ModelSelection, string> = {
        and: '/api/perceptron/and',
        or: '/api/perceptron/or',
        'mlp-xor': '/api/mlp-xor',
        ann: '/api/ann',
        resnet18: '/api/resnet18',
        convnext: '/api/convnext',
        efficientnet: '/api/efficientnet',
        cnn: '/api/cnn',
        lstm: '/api/lstm',
        gru: '/api/gru',
        rnn: '/api/rnn',
      }
      const response = await fetch(endpoints[model])
      const contentType = response.headers.get('content-type') ?? ''
      if (!contentType.toLowerCase().includes('application/json')) {
        throw new Error('The Flask API returned a non-JSON response')
      }
      const payload: unknown = await response.json()

      if (!response.ok) {
        const message =
          isRecord(payload) && typeof payload.error === 'string'
            ? payload.error
            : `Request failed with HTTP ${response.status}`
        throw new Error(message)
      }

      if (model === 'and' || model === 'or') {
        if (!isOperationResult(payload)) {
          throw new Error('The server returned an invalid model result')
        }
        if (requestId === modelTestRequestId.current) {
          setResult({ kind: 'operation', data: payload })
        }
      } else if (model === 'mlp-xor') {
        if (!isXorResult(payload)) {
          throw new Error('The server returned an invalid MLP XOR result')
        }
        if (requestId === modelTestRequestId.current) {
          setResult({ kind: 'xor', data: payload })
        }
      } else if (model === 'rnn' || model === 'lstm' || model === 'gru') {
        if (!isTemperatureForecastResult(payload)) {
          throw new Error('The server returned an invalid temperature forecast')
        }
        if (requestId === modelTestRequestId.current) {
          setResult({ kind: 'forecast', data: payload })
        }
      } else if (model === 'ann') {
        if (!isAnnResult(payload)) {
          throw new Error('The server returned an invalid ANN result')
        }
        if (requestId === modelTestRequestId.current) {
          setResult({ kind: 'ann', data: payload })
        }
      } else {
        if (!isVisionModelResult(payload)) {
          throw new Error('The server returned an invalid vision model result')
        }
        if (requestId === modelTestRequestId.current) {
          setResult({ kind: 'vision', data: payload })
        }
      }
    } catch (requestError) {
      if (requestId === modelTestRequestId.current) {
        setError(
          requestError instanceof Error
            ? requestError.message
            : 'Unable to load the model result',
        )
      }
    } finally {
      if (requestId === modelTestRequestId.current) {
        setIsLoading(false)
      }
    }
  }

  function showHome() {
    modelTestRequestId.current += 1
    setIsImagePredictionSelected(false)
    setSelectedModel(null)
    setResult(null)
    setError(null)
    setIsLoading(false)
  }

  function showImagePrediction() {
    modelTestRequestId.current += 1
    setIsImagePredictionSelected(true)
    setSelectedModel(null)
    setResult(null)
    setError(null)
    setIsLoading(false)
  }

  function choosePredictionImage(file: File | undefined) {
    if (!file || isPredicting) {
      return
    }

    setImagePrediction(null)
    if (!['image/jpeg', 'image/png'].includes(file.type)) {
      setSelectedImage(null)
      updateImagePreview(null)
      setPredictionError('Choose a JPG, JPEG, or PNG image.')
      if (imageInputRef.current) {
        imageInputRef.current.value = ''
      }
      return
    }
    if (file.size > 10 * 1024 * 1024) {
      setSelectedImage(null)
      updateImagePreview(null)
      setPredictionError('The image must be 10 MB or smaller.')
      if (imageInputRef.current) {
        imageInputRef.current.value = ''
      }
      return
    }

    setSelectedImage(file)
    updateImagePreview(file)
    setPredictionError(null)
  }

  function selectPredictionModel(model: PredictionModel) {
    setPredictionModel(model)
    setImagePrediction(null)
    setPredictionError(null)
  }

  function handleImageChange(event: ChangeEvent<HTMLInputElement>) {
    choosePredictionImage(event.target.files?.[0])
  }

  function handleImageDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    choosePredictionImage(event.dataTransfer.files[0])
  }

  async function generateImagePrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!selectedImage) {
      setPredictionError('Choose a weather image before generating a prediction.')
      return
    }

    setIsPredicting(true)
    setPredictionError(null)
    setImagePrediction(null)
    const formData = new FormData()
    formData.append('image', selectedImage)
    formData.append('model', predictionModel)

    try {
      const response = await fetch('/api/predict-image', {
        method: 'POST',
        body: formData,
      })
      const payload: unknown = await response.json()
      if (!response.ok) {
        const message =
          isRecord(payload) && typeof payload.error === 'string'
            ? payload.error
            : `Prediction failed with HTTP ${response.status}`
        throw new Error(message)
      }
      if (!isImagePredictionResult(payload)) {
        throw new Error('The server returned an invalid image prediction')
      }
      setImagePrediction(payload)
    } catch (requestError) {
      setPredictionError(
        requestError instanceof Error
          ? requestError.message
          : 'Unable to generate an image prediction',
      )
    } finally {
      setIsPredicting(false)
    }
  }

  function resetImagePrediction() {
    setSelectedImage(null)
    updateImagePreview(null)
    setImagePrediction(null)
    setPredictionError(null)
    if (imageInputRef.current) {
      imageInputRef.current.value = ''
    }
  }

  const selectedPredictionModelName =
    predictionModels.find((model) => model.id === predictionModel)?.name ??
    predictionModel
  const selectedWeatherStatDetails =
    weatherStats.find((stat) => stat.id === selectedWeatherStat) ?? null
  const selectedWeatherStatShare = selectedWeatherStatDetails
    ? (
        (selectedWeatherStatDetails.count / totalWeatherImages) *
        100
      ).toFixed(1)
    : null
  const selectedWeatherStatDescription = selectedWeatherStatDetails
    ? selectedWeatherStatDetails.id === 'total'
      ? `${selectedWeatherStatDetails.count.toLocaleString()} labeled images across four weather classes.`
      : `${selectedWeatherStatDetails.count.toLocaleString()} labeled images make up ${selectedWeatherStatShare}% of the dataset.`
    : null

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <a className="brand" href="#home">
          <span aria-hidden="true" className="brand-icon">
            <svg fill="none" viewBox="0 0 32 32">
              <path
                d="M9.2 23.2h13.2a5.1 5.1 0 0 0 .5-10.2 7.1 7.1 0 0 0-13.6 1.3 4.5 4.5 0 0 0-.1 8.9Z"
                stroke="currentColor"
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth="2"
              />
              <path
                d="M22.5 5.5v3m5-1-2.1 2.1m3.1 2h-3"
                stroke="currentColor"
                strokeLinecap="round"
                strokeWidth="2"
              />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>WeatherLab</strong>
            <small>MODEL STUDIO</small>
          </span>
        </a>

        <nav aria-label="Primary navigation" className="sidebar-nav">
          <p className="sidebar-section-label">Workspace</p>
          <button
            aria-current={
              selectedModel === null && !isImagePredictionSelected
                ? 'page'
                : undefined
            }
            className={`sidebar-link home-link${selectedModel === null && !isImagePredictionSelected ? ' active' : ''}`}
            onClick={showHome}
            type="button"
          >
            <SidebarIcon name="home" />
            <span>Home</span>
          </button>
          <button
            aria-current={isImagePredictionSelected ? 'page' : undefined}
            className={`sidebar-link home-link${isImagePredictionSelected ? ' active' : ''}`}
            onClick={showImagePrediction}
            type="button"
          >
            <SidebarIcon name="image" />
            <span>Image Prediction</span>
          </button>
          <p className="sidebar-section-label model-section-label">
            Model library
          </p>
          <button
            aria-expanded={isModelOpen}
            className={`sidebar-link parent-link${isModelOpen ? ' expanded' : ''}`}
            onClick={() => setIsModelOpen((open) => !open)}
            type="button"
          >
            <SidebarIcon name="logic" />
            <span>Perceptron</span>
            <span aria-hidden="true" className="dropdown-chevron">
              {isModelOpen ? '⌄' : '›'}
            </span>
          </button>

          {isModelOpen && (
            <div className="submenu">
              <button
                aria-current={selectedModel === 'and' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'and' ? ' active' : ''}`}
                onClick={() => selectModel('and')}
                type="button"
              >
                AND operation
              </button>
              <button
                aria-current={selectedModel === 'or' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'or' ? ' active' : ''}`}
                onClick={() => selectModel('or')}
                type="button"
              >
                OR operation
              </button>
              <button
                aria-current={selectedModel === 'mlp-xor' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'mlp-xor' ? ' active' : ''}`}
                onClick={() => selectModel('mlp-xor')}
                type="button"
              >
                MLP XOR
              </button>
            </div>
          )}

          <button
            aria-expanded={isNeuralNetworksOpen}
            className={`sidebar-link parent-link${isNeuralNetworksOpen ? ' expanded' : ''}`}
            onClick={() => setIsNeuralNetworksOpen((open) => !open)}
            type="button"
          >
            <SidebarIcon name="network" />
            <span>Neural Networks</span>
            <span aria-hidden="true" className="dropdown-chevron">
              {isNeuralNetworksOpen ? '⌄' : '›'}
            </span>
          </button>

          {isNeuralNetworksOpen && (
            <div className="submenu">
              <button
                aria-current={selectedModel === 'ann' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'ann' ? ' active' : ''}`}
                onClick={() => selectModel('ann')}
                type="button"
              >
                ANN
              </button>
              <button
                aria-current={selectedModel === 'cnn' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'cnn' ? ' active' : ''}`}
                onClick={() => selectModel('cnn')}
                type="button"
              >
                CNN
              </button>
              <button
                aria-current={selectedModel === 'resnet18' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'resnet18' ? ' active' : ''}`}
                onClick={() => selectModel('resnet18')}
                type="button"
              >
                ResNet
              </button>
              <button
                aria-current={selectedModel === 'convnext' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'convnext' ? ' active' : ''}`}
                onClick={() => selectModel('convnext')}
                type="button"
              >
                ConvNext
              </button>
              <button
                aria-current={selectedModel === 'efficientnet' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'efficientnet' ? ' active' : ''}`}
                onClick={() => selectModel('efficientnet')}
                type="button"
              >
                EfficientNet
              </button>
            </div>
          )}

          <button
            aria-expanded={isSequentialModelsOpen}
            className={`sidebar-link parent-link${isSequentialModelsOpen ? ' expanded' : ''}`}
            onClick={() => setIsSequentialModelsOpen((open) => !open)}
            type="button"
          >
            <SidebarIcon name="sequence" />
            <span>Sequential Models</span>
            <span aria-hidden="true" className="dropdown-chevron">
              {isSequentialModelsOpen ? '⌄' : '›'}
            </span>
          </button>

          {isSequentialModelsOpen && (
            <div className="submenu">
              <button
                aria-current={selectedModel === 'rnn' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'rnn' ? ' active' : ''}`}
                onClick={() => selectModel('rnn')}
                type="button"
              >
                RNN
              </button>
              <button
                aria-current={selectedModel === 'lstm' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'lstm' ? ' active' : ''}`}
                onClick={() => selectModel('lstm')}
                type="button"
              >
                LSTM
              </button>
              <button
                aria-current={selectedModel === 'gru' ? 'page' : undefined}
                className={`sidebar-link submenu-link${selectedModel === 'gru' ? ' active' : ''}`}
                onClick={() => selectModel('gru')}
                type="button"
              >
                GRU
              </button>
            </div>
          )}
        </nav>

      </aside>

      <main className="content" id="home">
        <header className="content-header">
          <span className="breadcrumb">
            {isImagePredictionSelected
              ? 'Home / Image Prediction'
              : selectedModel
              ? `Home / ${modelCategories[selectedModel]} / ${modelNames[selectedModel]}`
              : 'Home'}
          </span>
        </header>

        <section
          aria-live="polite"
          className={`operation-content${isImagePredictionSelected ? ' image-prediction-content' : ''}`}
        >
          {isImagePredictionSelected && (
            <div className="image-prediction-page">
              <div className="image-prediction-grid">
                <form
                  className="prediction-card prediction-config"
                  onSubmit={generateImagePrediction}
                >
                  <div className="prediction-card-heading">
                    <div>
                      <h1>Prediction Configuration</h1>
                      <p>Select a model and upload a weather image.</p>
                    </div>
                    <span aria-hidden="true" className="prediction-heading-icon">
                      ↑
                    </span>
                  </div>

                  <label className="prediction-field-label" htmlFor="prediction-model">
                    Select Deep Learning Model
                  </label>
                  <select
                    className="prediction-model-select"
                    disabled={isPredicting}
                    id="prediction-model"
                    onChange={(event) => {
                      const selectedModel = predictionModels.find(
                        (model) => model.id === event.target.value,
                      )
                      if (selectedModel) {
                        selectPredictionModel(selectedModel.id)
                      }
                    }}
                    value={predictionModel}
                  >
                    {predictionModels.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.name}
                      </option>
                    ))}
                  </select>
                  <p className="prediction-helper">
                    Each model applies its own image dimensions and normalization.
                  </p>

                  {predictionModels
                    .filter((model) => model.id === predictionModel)
                    .map((model) => (
                      <div className="selected-model-details" key={model.id}>
                        <div className="selected-model-title">
                          <span className={`model-initial model-${model.id}`}>
                            {model.shortName}
                          </span>
                          <div>
                            <strong>{model.name}</strong>
                            <span>{model.description}</span>
                          </div>
                        </div>
                        <p>
                          Classifies the image into one of the weather categories
                          learned from your dataset.
                        </p>
                        <div className="prediction-detail-grid">
                          <div>
                            <span>Input dimensions</span>
                            <strong>{model.inputSize}</strong>
                          </div>
                          <div>
                            <span>Normalization</span>
                            <strong>{model.preprocessing}</strong>
                          </div>
                          <div>
                            <span>Weather classes</span>
                            <strong>{weatherClasses.length} categories</strong>
                          </div>
                          <div>
                            <span>Model setup</span>
                            <strong>On first prediction</strong>
                          </div>
                        </div>
                      </div>
                    ))}

                  <label className="prediction-field-label upload-label" htmlFor="weather-image">
                    Upload Weather Image
                  </label>
                  <label
                    className={`image-dropzone${selectedImage ? ' has-image' : ''}`}
                    htmlFor="weather-image"
                    onDragOver={(event) => event.preventDefault()}
                    onDrop={handleImageDrop}
                  >
                    <input
                      accept="image/jpeg,image/png"
                      aria-label="Choose a weather image"
                      className="image-file-input"
                      disabled={isPredicting}
                      id="weather-image"
                      onChange={handleImageChange}
                      ref={imageInputRef}
                      type="file"
                    />
                    {imagePreviewUrl ? (
                      <img
                        alt={`Selected image: ${selectedImage?.name ?? ''}`}
                        className="image-preview"
                        src={imagePreviewUrl}
                      />
                    ) : (
                      <span className="dropzone-prompt">
                        <span aria-hidden="true" className="upload-icon">
                          ↑
                        </span>
                        <strong>Drag and drop an image here</strong>
                        <span>or click to browse your computer</span>
                        <small>JPG, JPEG, PNG · Request limit 10 MB</small>
                      </span>
                    )}
                  </label>
                  <div className="selected-image-name">
                    {selectedImage ? selectedImage.name : 'No image selected'}
                  </div>

                  <div className="prediction-actions">
                    <button
                      className="generate-prediction-button"
                      disabled={!selectedImage || isPredicting}
                      type="submit"
                    >
                      {isPredicting ? 'Generating Prediction…' : 'Generate Prediction'}
                    </button>
                    <button
                      className="reset-prediction-button"
                      disabled={isPredicting}
                      onClick={resetImagePrediction}
                      type="button"
                    >
                      Reset
                    </button>
                  </div>
                  {predictionError && (
                    <p className="prediction-error" role="alert">
                      {predictionError}
                    </p>
                  )}
                </form>

                <aside className="prediction-card available-models-card">
                  <div className="prediction-card-heading">
                    <div>
                      <h2>Available Models</h2>
                      <p>Select one of the weather classification models.</p>
                    </div>
                  </div>
                  <div aria-label="Available prediction models" className="available-model-list">
                    {predictionModels.map((model) => (
                      <button
                        aria-pressed={predictionModel === model.id}
                        className={`available-model-option${predictionModel === model.id ? ' selected' : ''}`}
                        disabled={isPredicting}
                        key={model.id}
                        onClick={() => selectPredictionModel(model.id)}
                        type="button"
                      >
                        <span className={`model-initial model-${model.id}`}>
                          {model.shortName}
                        </span>
                        <span className="available-model-info">
                          <strong>{model.name}</strong>
                          <span>Input: {model.inputSize}</span>
                          <span>{model.description}</span>
                        </span>
                        <span className="model-availability">Available</span>
                      </button>
                    ))}
                  </div>

                  <div className="possible-classes">
                    <h3>Possible Classification Results</h3>
                    {weatherClasses.map((weatherClass, index) => (
                      <div className="possible-class" key={weatherClass}>
                        <span className={`class-dot class-dot-${index}`} />
                        <div>
                          <strong>{weatherClass}</strong>
                          <p>
                            The model classifies the image as {weatherClass.toLowerCase()} weather.
                          </p>
                        </div>
                      </div>
                    ))}
                  </div>
                </aside>
              </div>

              <section
                aria-label="Image prediction result"
                className={`prediction-result-card${imagePrediction ? ' has-result' : ''}`}
              >
                {isPredicting ? (
                  <div className="prediction-empty-state">
                    <span aria-hidden="true" className="prediction-state-icon">
                      …
                    </span>
                    <h2>Generating Prediction</h2>
                    <p>
                      The selected model is being prepared and your image is being
                      analyzed. First-time setup may take longer.
                    </p>
                  </div>
                ) : imagePrediction ? (
                  <div className="prediction-result-content">
                    <div className="prediction-result-summary">
                      <span aria-hidden="true" className="prediction-state-icon">
                        ✓
                      </span>
                      <div>
                        <p className="eyebrow">PREDICTION RESULT</p>
                        <h2>{imagePrediction.predicted_class}</h2>
                        <p>
                          {selectedPredictionModelName} is most confident this image shows{' '}
                          {imagePrediction.predicted_class.toLowerCase()} weather.
                        </p>
                      </div>
                      <strong className="prediction-confidence">
                        {(imagePrediction.confidence * 100).toFixed(1)}%
                        <span>confidence</span>
                      </strong>
                    </div>
                    <div className="prediction-probabilities">
                      {imagePrediction.probabilities.map((item) => (
                        <div className="probability-row" key={item.class_name}>
                          <div className="probability-label">
                            <span>{item.class_name}</span>
                            <strong>{(item.probability * 100).toFixed(1)}%</strong>
                          </div>
                          <div
                            aria-label={`${item.class_name} probability`}
                            className="probability-track"
                          >
                            <span
                              style={{
                                width: `${Math.max(0, Math.min(100, item.probability * 100))}%`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="prediction-empty-state">
                    <span aria-hidden="true" className="prediction-state-icon">
                      ⌕
                    </span>
                    <h2>Waiting for Prediction</h2>
                    <p>
                      Upload a weather image and select an available model to
                      generate classification results.
                    </p>
                  </div>
                )}
              </section>
            </div>
          )}

          {!selectedModel && !isImagePredictionSelected && (
            <div className="home-page">
              <div className="home-heading">
                <div className="home-heading-copy">
                  <p className="eyebrow">WEATHER INTELLIGENCE</p>
                  <h1>Weather model dashboard</h1>
                  <p>
                    Explore your dataset and compare machine-learning models.
                  </p>
                </div>
                <button
                  className="home-predict-button"
                  onClick={showImagePrediction}
                  type="button"
                >
                  <SidebarIcon name="image" />
                  Analyze an image
                </button>
              </div>
              <section aria-label="Weather dataset summary" className="home-stats">
                {weatherStats.map((stat) => (
                  <button
                    aria-pressed={selectedWeatherStat === stat.id}
                    className={`home-stat-card${stat.id === 'total' ? ' home-stat-total' : ''}${selectedWeatherStat === stat.id ? ' selected' : ''}`}
                    key={stat.id}
                    onClick={() =>
                      setSelectedWeatherStat((current) =>
                        current === stat.id ? null : stat.id,
                      )
                    }
                    type="button"
                  >
                    <span className="home-stat-top">
                      <span className="home-stat-label">{stat.label}</span>
                      <span aria-hidden="true" className="home-stat-arrow">
                        {selectedWeatherStat === stat.id ? '−' : '+'}
                      </span>
                    </span>
                    <strong>{stat.count.toLocaleString()}</strong>
                    <span className="home-stat-footnote">{stat.footnote}</span>
                  </button>
                ))}
              </section>
              {selectedWeatherStatDetails && (
                <section
                  aria-labelledby="home-stat-detail-title"
                  aria-live="polite"
                  className="home-stat-detail"
                >
                  <div className="home-stat-detail-copy">
                    <p className="eyebrow">DATASET INSIGHT</p>
                    <h2 id="home-stat-detail-title">
                      {selectedWeatherStatDetails.label}
                    </h2>
                    <p>{selectedWeatherStatDescription}</p>
                  </div>
                  <div className="home-stat-detail-action">
                    <span>
                      {selectedWeatherStatShare}
                      <small>% of dataset</small>
                    </span>
                    <button onClick={showImagePrediction} type="button">
                      Try image prediction <span aria-hidden="true">→</span>
                    </button>
                  </div>
                </section>
              )}
              <div className="model-library-heading">
                <div>
                  <p className="eyebrow">MODEL LIBRARY</p>
                  <h2>Explore models</h2>
                </div>
                <span>{modelSelections.length} experiments</span>
              </div>
              <div className="model-card-grid">
                {modelSelections.map((model) => (
                  <button
                    className="model-card"
                    key={model}
                    onClick={() => selectModel(model)}
                    type="button"
                  >
                    <span className="model-card-top">
                      <span aria-hidden="true" className="model-card-symbol">
                        {modelNames[model].slice(0, 1)}
                      </span>
                      <span aria-hidden="true" className="model-card-arrow">
                        ↗
                      </span>
                    </span>
                    <span className="model-card-category">
                      {modelCategories[model]}
                    </span>
                    <strong>{modelNames[model]}</strong>
                    <span className="model-card-action">
                      Open model <span aria-hidden="true">→</span>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {selectedModel && (
            <>
              <div className="operation-heading">
                <p className="eyebrow">MODEL RESULTS</p>
                <h1>{modelNames[selectedModel]}</h1>
                <p>Results generated by the selected model.</p>
                <button
                  className="model-test-button"
                  disabled={isLoading}
                  onClick={() => testModel(selectedModel)}
                  type="button"
                >
                  {isLoading ? 'Testing…' : result ? 'Test again' : 'Test'}
                </button>
              </div>

              {isLoading && (
                <p className="status-message" role="status">
                  Testing model…
                </p>
              )}
              {!isLoading && !result && !error && (
                <p className="status-message">
                  {selectedModel === 'rnn' ||
                  selectedModel === 'lstm' ||
                  selectedModel === 'gru'
                    ? 'Each test trains a temperature forecasting model on the daily temperature dataset.'
                    : 'The first test trains and saves this model. Later tests recompute metrics without retraining.'}
                </p>
              )}

              {error && (
                <p className="error-message" role="alert">
                  {error}. Start the Flask server with{' '}
                  <code>python -m models.app</code> and try again.
                </p>
              )}

              {result?.kind === 'operation' && (
                <>
                  <section className="result-panel plot-panel">
                    <div className="result-panel-heading">
                      <h2>{result.data.operation} input plot</h2>
                      <span>Decision boundary</span>
                    </div>
                    <div className="plot-content">
                      <OperationPlot
                        operation={result.data.operation}
                        chartUrl={result.data.chart_url}
                      />
                      <div className="plot-legend">
                        <span><i className="legend-dot class-zero" />Output 0</span>
                        <span><i className="legend-dot class-one" />Output 1</span>
                      </div>
                    </div>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>{result.data.operation} truth table</h2>
                      <span>2 binary inputs</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Input x₁</th>
                          <th scope="col">Input x₂</th>
                          <th scope="col">Output</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.rows.map((row) => (
                          <tr key={`${row.x1}-${row.x2}`}>
                            <td>{row.x1}</td>
                            <td>{row.x2}</td>
                            <td>
                              <span
                                className={`output-value${row.output === 1 ? ' on' : ''}`}
                              >
                                {row.output}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>
                </>
              )}

              {result?.kind === 'xor' && (
                <>
                  <section className="result-panel plot-panel">
                    <div className="result-panel-heading">
                      <h2>XOR input plot</h2>
                      <span>
                        Accuracy: {(result.data.accuracy * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="plot-content">
                      <XorPlot chartUrl={result.data.chart_url} />
                      <div className="plot-legend">
                        <span><i className="legend-dot class-zero" />Expected class 0</span>
                        <span><i className="legend-dot class-one" />Expected class 1</span>
                        <span><i className="legend-dot incorrect-ring" />Incorrect prediction</span>
                      </div>
                    </div>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>XOR predictions</h2>
                      <span>Generated truth-table samples</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Input x₁</th>
                          <th scope="col">Input x₂</th>
                          <th scope="col">Expected</th>
                          <th scope="col">Predicted</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.rows.map((row) => (
                          <tr key={`${row.x1}-${row.x2}`}>
                            <td>{row.x1}</td>
                            <td>{row.x2}</td>
                            <td>{row.expected}</td>
                            <td>
                              <span
                                className={`output-value${row.expected === row.predicted ? ' on' : ''}`}
                              >
                                {row.predicted}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>
                </>
              )}

              {result?.kind === 'forecast' && (
                <>
                  <section aria-label="Temperature forecast metrics" className="ann-summary rnn-summary">
                    <article>
                      <span>NEXT-DAY PREDICTION</span>
                      <strong>{result.data.next_temperature.toFixed(2)} °C</strong>
                    </article>
                    <article>
                      <span>RMSE</span>
                      <strong>{result.data.rmse.toFixed(3)}</strong>
                    </article>
                    <article>
                      <span>MAE</span>
                      <strong>{result.data.mae.toFixed(3)}</strong>
                    </article>
                  </section>

                  <section
                    aria-label={`${result.data.model} temperature chart`}
                    className="chart-grid expanded-chart-grid"
                  >
                    <LineChart
                      imageUrl={result.data.chart_url}
                      title="Temperature predictions"
                    />
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Dataset sequence</h2>
                      <span>
                        {result.data.total_records} records ·{' '}
                        {result.data.sequence_length}-day input
                      </span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Sequence position</th>
                          <th scope="col">Minimum temperature (°C)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.recent_values.map((value, index) => (
                          <tr key={`${index}-${value}`}>
                            <td>Day {index + 1}</td>
                            <td>{value.toFixed(1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Test predictions</h2>
                      <span>
                        {result.data.train_records} train ·{' '}
                        {result.data.test_records} test
                      </span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Test day</th>
                          <th scope="col">Actual (°C)</th>
                          <th scope="col">Predicted (°C)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.predictions.map((row) => (
                          <tr key={row.index}>
                            <td>{row.index}</td>
                            <td>{row.actual.toFixed(2)}</td>
                            <td>{row.predicted.toFixed(2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>
                </>
              )}

              {result?.kind === 'ann' && (
                <>
                  <section className="ann-summary">
                    <article>
                      <span>TEST ACCURACY</span>
                      <strong>
                        {(result.data.test_accuracy * 100).toFixed(1)}%
                      </strong>
                    </article>
                    <article>
                      <span>TRAINING IMAGES</span>
                      <strong>{result.data.train_samples}</strong>
                    </article>
                    <article>
                      <span>TEST IMAGES</span>
                      <strong>{result.data.test_samples}</strong>
                    </article>
                  </section>

                  <section aria-label="ANN classes" className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Weather classes</h2>
                      <span>{result.data.classes.length} categories</span>
                    </div>
                    <div className="ann-class-list">
                      {result.data.classes.map((name) => (
                        <span className="ann-class-tag" key={name}>
                          {name}
                        </span>
                      ))}
                    </div>
                  </section>

                  <section
                    aria-label="ANN training graphs"
                    className="chart-grid expanded-chart-grid"
                  >
                    <LineChart
                      imageUrl={result.data.chart_urls.loss}
                      title="Training loss"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.accuracy}
                      title="Training accuracy"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.confusion_matrix}
                      title="Confusion matrix"
                    />
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Training results</h2>
                      <span>{result.data.epochs.length} epochs</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Epoch</th>
                          <th scope="col">Loss</th>
                          <th scope="col">Accuracy</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.epochs.map((epoch) => (
                          <tr key={epoch.epoch}>
                            <td>{epoch.epoch}</td>
                            <td>{epoch.loss.toFixed(4)}</td>
                            <td>{(epoch.accuracy * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Confusion matrix</h2>
                      <span>Rows: actual · Columns: predicted</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Actual</th>
                          {result.data.classes.map((name) => (
                            <th key={name} scope="col">
                              {name}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {result.data.confusion_matrix.map((row, index) => (
                          <tr key={result.data.classes[index]}>
                            <th scope="row">{result.data.classes[index]}</th>
                            {row.map((count, columnIndex) => (
                              <td key={`${index}-${columnIndex}`}>{count}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>

                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>Classification report</h2>
                      <span>Test set</span>
                    </div>
                    <table className="result-table">
                      <thead>
                        <tr>
                          <th scope="col">Class</th>
                          <th scope="col">Precision</th>
                          <th scope="col">Recall</th>
                          <th scope="col">F1 score</th>
                          <th scope="col">Support</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(result.data.classification_report)
                          .filter(
                            (entry): entry is [string, ClassMetrics] =>
                              isClassMetrics(entry[1]),
                          )
                          .map(([name, metrics]) => (
                            <tr key={name}>
                              <td>{name}</td>
                              <td>{metrics.precision.toFixed(3)}</td>
                              <td>{metrics.recall.toFixed(3)}</td>
                              <td>{metrics['f1-score'].toFixed(3)}</td>
                              <td>{metrics.support}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </section>

                  <TestImagePredictions
                    samples={result.data.sample_predictions}
                  />
                </>
              )}

              {result?.kind === 'vision' && (
                <>
                  <section className="result-panel">
                    <div className="result-panel-heading">
                      <h2>{result.data.model} evaluation</h2>
                      <span>{result.data.epochs} training epochs</span>
                    </div>
                  </section>

                  <section className="ann-summary">
                    <article>
                      <span>TEST ACCURACY</span>
                      <strong>
                        {(result.data.test_accuracy * 100).toFixed(1)}%
                      </strong>
                    </article>
                    <article>
                      <span>TRAINING IMAGES</span>
                      <strong>{result.data.train_samples}</strong>
                    </article>
                    <article>
                      <span>TEST IMAGES</span>
                      <strong>{result.data.test_samples}</strong>
                    </article>
                  </section>

                  <section
                    aria-label={`${result.data.model} training graphs`}
                    className={`chart-grid${['LSTM', 'GRU', 'CNN', 'ResNet', 'ConvNext', 'EfficientNet'].includes(result.data.model) ? ' expanded-chart-grid' : ''}`}
                  >
                    <LineChart
                      imageUrl={result.data.chart_urls.loss}
                      title="Training loss"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.accuracy}
                      title="Training accuracy"
                    />
                    <LineChart
                      imageUrl={result.data.chart_urls.confusion_matrix}
                      title="Confusion matrix"
                    />
                  </section>

                  <ClassificationPanels
                    classes={result.data.classes}
                    confusionMatrix={result.data.confusion_matrix}
                    classificationReport={result.data.classification_report}
                  />
                  <TestImagePredictions
                    samples={result.data.sample_predictions}
                  />
                </>
              )}
            </>
          )}
        </section>
      </main>
    </div>
  )
}

export default App
