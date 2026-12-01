# INVERTA 🎞️
### AI-Powered Synthetic Colour Film-Negative Restoration

**INVERTA** is an image-to-image restoration project that uses deep learning to transform simulated colour film-negative images into positive-looking photographs.

The project uses a **U-Net convolutional neural network built with PyTorch**. It learns from paired images, where a synthetically generated negative image is provided as input and its corresponding original positive image is used as the target.

> **Important:** The current model is trained on synthetic negatives generated from ordinary photographs, not on a verified dataset of real scanned film negatives. Its performance on real physical film negatives may therefore differ.

---

## 🎯 Project Objective

The objective of INVERTA is to explore whether a deep-learning image-restoration model can learn the transformation from a simulated colour film negative back to its corresponding positive image.

The project covers the complete workflow, from image collection and synthetic negative generation to model training, evaluation and image restoration through a Streamlit application.

## ⚙️ How It Works

The project follows these steps:

1. **Collect Photographs** – Images are collected from Unsplash and Wikimedia Commons.
2. **Inspect and Prepare Images** – Images are checked for readability, dimensions and duplicates. Matching positive and negative image pairs are prepared.
3. **Generate Synthetic Negatives** – An image-processing pipeline applies:
   - Colour inversion
   - Channel-specific gamma transformation
   - Colour cross-talk
   - Orange film-base mask
   - Synthetic film grain
   - Slight Gaussian blur to simulate softness
4. **Split the Dataset** – Paired images are divided into training, validation and testing sets.
5. **Train the Model** – A U-Net learns to map synthetic negative images to their corresponding positive images.
6. **Evaluate the Model** – The trained model is evaluated using L1 Loss, PSNR and SSIM.
7. **Restore Images** – The best saved model is used to predict positive-looking images from uploaded negative images.

## 🧠 Model Architecture

INVERTA uses a U-Net convolutional neural network implemented using PyTorch.

| Component | Configuration |
|---|---|
| Architecture | U-Net |
| Framework | PyTorch |
| Input channels | 3 (RGB) |
| Output channels | 3 (RGB) |
| Training image size | 256 × 256 |
| Encoder channels | 32 → 64 → 128 → 256 |
| Bottleneck channels | 512 |
| Decoder | Transposed convolutions with skip connections |
| Output activation | Sigmoid |
| Trainable parameters | 7,766,051 |

## 📂 Dataset

The recorded dataset used for training and evaluation contains **314 paired images**.

| Dataset Split | Image Pairs |
|---|---:|
| Training | 219 |
| Validation | 47 |
| Testing | 48 |
| **Total** | **314** |

Each image pair contains:

- **Negative Image:** The synthetically transformed input photograph.
- **Positive Image:** The corresponding original photograph used as the target.

The dataset was divided using a 70% / 15% / 15% split with random seed `42`.

## 🏋️ Training Configuration

The following configuration was used for the recorded training experiment.

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Model | U-Net |
| Loss Function | L1 Loss |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Epochs | 30 |
| Batch Size | 4 |
| Image Size | 256 × 256 |
| Training Device | NVIDIA Tesla T4 GPU |

### Model Checkpoints

Two model checkpoints were saved during training:

**Best Model**
```text
models/inverta_unet_best.pth
```

Contains the checkpoint with the lowest validation loss.

**Final Model**
```text
models/inverta_unet_final.pth
```

Contains the model checkpoint from the final training epoch.

For inference, INVERTA uses the best checkpoint rather than assuming the final-epoch checkpoint performs better.

## 📊 Model Evaluation

The best checkpoint was evaluated on 48 held-out test image pairs.

| Evaluation Metric | Average Result |
|---|---:|
| L1 Loss | 0.021950 |
| PSNR | 30.9442 dB |
| SSIM | 0.9281 |

These results represent performance on the synthetic test dataset. They should not be interpreted as a guarantee of equivalent performance on real-world film negatives or images outside the training distribution.

## 🖥️ Streamlit Application

INVERTA includes a Streamlit application that allows users to interact with the trained U-Net model.

### Application Workflow

1. Upload a film-negative image.
2. Preview the uploaded negative photograph.
3. Click the **Restore My Photograph** button.
4. The application loads the trained U-Net model.
5. The uploaded image is resized, padded and normalized.
6. The model generates a positive-looking image.
7. Preview the restored photograph.
8. Download the restored image in PNG format.

### Application Features

- Image upload support for JPG, JPEG, PNG and WEBP.
- Original negative image preview.
- AI-powered image restoration using the trained U-Net.
- Side-by-side original and restored image display.
- Download restored images in PNG format.
- Custom darkroom-inspired user interface.

The application performs inference using the PyTorch model directly. It does not require an external inference API.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep-learning framework |
| U-Net | Image-to-image restoration architecture |
| NumPy | Numerical operations |
| OpenCV | Image processing |
| Pillow | Image loading and manipulation |
| Streamlit | Interactive web application |
| Jupyter Notebook | Experimentation and model development |

## 🚀 Installation and Setup

Follow these steps to run INVERTA locally.

### 1. Clone the Repository

```bash
git clone <https://github.com/syed-arkaanali>
cd INVERTA
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

The frontend dependencies are maintained inside `deployment/frontend/requirements.txt`.

```bash
pip install -r deployment/frontend/requirements.txt
```

### 4. Ensure the Model Checkpoint Is Available

Make sure the best trained model checkpoint is available at:

```text
models/inverta_unet_best.pth
```

The application expects this checkpoint in the root `models/` directory.

### 5. Run the Application

From the project root directory, execute:

```bash
streamlit run deployment/frontend/app.py
```

The application will start locally and Streamlit will provide the address to access it in your browser.

## 📁 Project Structure

```text
INVERTA/
│
├── .vscode/
│
├── data/
│   ├── Metadata/
│   ├── pairs_synthetic/
│   ├── processed/
│   ├── raw_image/
│   └── split/
│
├── deployment/
│   └── frontend/
│       ├── assets/
│       ├── app.py
│       └── requirements.txt
│
├── models/
│   ├── inverta_unet_best.pth
│   └── inverta_unet_final.pth
│
├── notebook/
│   ├── results/
│   ├── 01_images.ipynb
│   ├── 02_make_negatives.ipynb
│   ├── 03_model.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_image_conversion_checking.ipynb
│
├── src/
│   └── data/
│       ├── download_images.py
│       └── make_negatives.py
│
├── test_pairs/
│   ├── negative_image.png
│   └── positive_image.png
│
└── README.md
```

**Note:** Large datasets and model checkpoints may be stored separately from the GitHub repository, depending on repository size limits. Make sure the required files are available before running the application.

## 🖼️ Image Sources and Attribution

The image-collection pipeline uses the following sources:

- [Unsplash](https://unsplash.com/)
- [Wikimedia Commons](https://commons.wikimedia.org/)

The collection script records image source, photographer/artist, licence name, licence URL and source page in its metadata CSV where available.

Before redistributing collected images or datasets, check the individual image licences and attribution requirements.

## ⚠️ Limitations

- The model is trained using synthetic negatives rather than verified real scanned film-negative/positive pairs.
- The recorded dataset contains 314 image pairs, which limits the diversity of training examples.
- Restoration quality may vary depending on image content, colour characteristics and negative styles.
- Performance on real film negatives has not been established by the reported synthetic test results.
- Image licensing and redistribution conditions must be checked individually.

## 🔮 Future Improvements

- Expand the dataset using appropriately licensed real film-negative/positive pairs.
- Test the model on photographs from different cameras, scanners and film stocks.
- Improve the synthetic negative-generation pipeline to represent a wider range of film characteristics.
- Experiment with alternative image-to-image restoration architectures.
- Improve restoration quality through additional training experiments.
- Add more inference examples and quantitative evaluation to the application.

## 🙌 Acknowledgements

Thanks to the photographers and contributors whose images are made available through Unsplash and Wikimedia Commons, subject to their respective licences.

---

## Project Information

| Detail | Information |
|---|---|
| Project Name | INVERTA |
| Project Type | Deep Learning / Image Restoration |
| Main Task | Synthetic Colour Film-Negative to Positive Restoration |
| Programming Language | Python |
| Deep-Learning Framework | PyTorch |
| Model Architecture | U-Net |
| Application Framework | Streamlit |

**INVERTA — Reimagining the past, one frame at a time.**