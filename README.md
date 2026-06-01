# Multimodal Product Classification

A professional machine learning pipeline that categorizes e-commerce product listings into fine-grained taxonomies by leveraging both textual metadata and product catalog images. By extracting dense feature embeddings using state-of-the-art deep learning architectures and combining them via an early-fusion strategy, the system achieves superior classification accuracy over single-modality baselines.

---

## 🚀 Pipeline Architecture

The classification framework operates as a modular multi-stage machine learning pipeline:

```mermaid
graph TD
    A[Raw E-Commerce Listings] --> B(Text Descriptions)
    A --> C(Catalog Images)
    
    B --> D[Language Encoder: MiniLM / GPT]
    C --> E[Visual Encoder: ResNet50 / ConvNeXt]
    
    D --> F[384D Text Embeddings]
    E --> G[2048D Visual Embeddings]
    
    F --> H[Early Fusion Layer: Concatenation]
    G --> H
    
    H --> I[Fused Feature Vectors]
    
    I --> J[Downstream Classifiers]
    J --> K[Logistic Regression / Random Forest]
    J --> L[Deep MLP Classifier]
    
    K --> M[Categorization Metrics]
    L --> M
```

1. **Feature Extraction (Embeddings):**
   - **Text Representation:** Product names and descriptions are mapped to a dense `384-dimensional` vector space using a pre-trained transformer model (`sentence-transformers/all-MiniLM-L6-v2`) to capture deep semantic context.
   - **Image Representation:** Catalog images are resized and preprocessed to a standard `224x224` resolution, then fed into pre-trained visual backbones (`ResNet50` or `ConvNeXtV2`) to extract dense visual representations.
2. **Multimodal Early Fusion:**
   - Fused representations are constructed by horizontally aligning and concatenating the textual and visual embedding vectors, producing a unified multi-concept feature representation containing both structural outlines and semantic attributes.
3. **Classification Classifiers:**
   - Fused feature vectors are evaluated on traditional baseline models (Logistic Regression, Random Forest) and a custom Keras Multi-Layer Perceptron (MLP) containing Batch Normalization and Dropout layers.

---

## 📊 Comparative Performance Results

Below is the comparative breakdown of categorization accuracy and F1 scores across different modality configurations on the evaluation test set:

| Modality Configuration | Model Class | Target Accuracy | Target Weighted F1 | Performance Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Image Only** | Deep MLP / Classic | **~75%** | **~70%** | Visual backbones capture shape profiles and brand color schemes, but are less effective at resolving fine-grained functional catalog classes. |
| **Text Only** | Deep MLP / Classic | **~85%** | **~80%** | Strong results due to rich, keyword-heavy descriptive terminology in e-commerce descriptions. |
| **Multimodal Fused** | Deep MLP / Classic | **>= 85%** | **>= 80%** | **Best Performance.** Fusing semantic contexts with visual outlines resolves catalog ambiguities, yielding the highest classification accuracy. |

### Key Findings
- **Early Fusion Synergy:** Concatenating visual and language vectors consistently outperforms single-modality configurations, demonstrating that multimodal fusion creates a significantly richer representation space.
- **Regularization Utility:** Incorporating Batch Normalization and Dropout layers ($p=0.2$) in the deep MLP architecture is essential to stabilize training and prevent overfitting on the concatenated high-dimensional embedding spaces.

---

## 📁 Repository Structure

```directory
├── Dockerfile                         # Standardized container environment setup
├── Multimodal Product Classification Interactive Results.ipynb  # Interactive execution results and evaluations
├── preprocessing(optional).ipynb     # Primary raw dataset ingestion and formatting utility
├── requirements.txt                   # Baseline pip dependencies
├── requirements_mac.txt               # M-series Mac GPU optimized dependencies
├── results/                           # Prediction outputs and target categorization reports
├── src/                               # Modular classification and embedding source code
│   ├── classifiers_classic_ml.py      # Logistic Regression and Random Forest models
│   ├── classifiers_mlp.py             # Custom Keras Early Fusion MLP Model
│   ├── nlp_models.py                  # Sentence-Transformers and GPT embedding engines
│   ├── utils.py                       # Train-test split, data merging, and downloading utilities
│   └── __init__.py
└── tests/                             # Automated pytest test suites
    ├── test_classifiers_classic_ml.py
    ├── test_classifiers_mlp.py
    ├── test_nlp_models.py
    ├── test_utils.py
    └── test_vision_embeddings_tf.py
```

---

## 🛠️ Installation & Setup

### Local Python Environment
Create a clean virtual environment using Python 3.9.6, and install the base requirements:

```bash
# Create and activate environment
python3 -m venv venv
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

If you are running on an M-series Apple Silicon Mac, install Metal-accelerated libraries for GPU acceleration:

```bash
pip install -r requirements_mac.txt
```

### Docker Integration
The pipeline is fully containerized for simplified, isolated local execution:

```bash
# 1. Build the Docker container
docker build -t multimodal-classification .

# 2. Spin up the container running Jupyter Notebook
docker run -p 8888:8888 -v $(pwd):/app multimodal-classification
```

After launching, navigate to the output local address token URL within your web browser to access the Jupyter environment.

---

## 🧪 Automated Testing

We maintain a suite of unit tests to verify mathematical dimensionalities and model logics. Execute tests locally by running:

```bash
pytest tests/ --disable-warnings
```