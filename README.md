# DenseViT-DR: A Hybrid DenseNet–Vision Transformer Framework for Diabetic Retinopathy Classification

Code for the paper **"A Hybrid DenseNet–Vision Transformer Framework for Diabetic Retinopathy Classification"**, ICCSDFAI 2026, published in IEEE Xplore.
DOI: [10.1109/ICCSDFAI70505.2026.11647987](https://doi.org/10.1109/ICCSDFAI70505.2026.11647987)

DenseViT-DR grades diabetic retinopathy into five severity levels from fundus photographs. A DenseNet121 branch captures local lesion detail and a Vision Transformer branch captures global context. The two feature sets are fused for classification.

## Results

| Evaluation | Accuracy |
|---|---|
| APTOS 2019 (Gaussian-filtered), held-out test split | **96.33%** |
| Independent clinical dataset, Bangladesh Eye Hospital (no fine-tuning) | **90.40%** |

## Method

1. Diabetic Retinopathy Gaussian-filtered dataset (derived from APTOS 2019), 5 classes, duplicate images removed, stratified 80 / 20 split
2. Resize to 224×224, scale to [0, 1]; the same Gaussian filtering is applied to the raw external images
3. **DenseViT-DR**: DenseNet121 branch ‖ ViT branch → concatenation → BatchNorm → Dense(256) → Dropout(0.4) → Dense(128) → Dropout(0.3) → Softmax(5)
4. Adam, lr 1e-5, batch 32, 25 epochs, categorical cross-entropy
5. Class-wise metrics, precision–recall and ROC curves, confusion matrix, Grad-CAM
6. Baselines under the same protocol: Swin-T, ViT-B/16, ConvNeXt-T, EfficientNet-B3, DenseNet121, ResNet-18, VGG16 and a basic CNN, with parameters, FLOPs and inference time
7. External validation on the Bangladesh Eye Hospital fundus set without fine-tuning

## Repository structure

```
diabetic-retinopathy-densevit-dr/
├── notebooks/
│   └── DenseViT_DR_Diabetic_Retinopathy.ipynb   full pipeline, runs top to bottom
├── requirements.txt
└── README.md
```

## Running it

Open the notebook in Google Colab (Runtime → Change runtime type → T4 GPU) and run all cells. The public training set is downloaded automatically with `kagglehub`. To run the external validation, set `EXTERNAL_DIR` to a folder with one sub-folder per class.

Locally: `pip install -r requirements.txt`, then open the notebook in Jupyter.

## Data

The public APTOS-derived dataset is fetched from Kaggle by the notebook. The Bangladesh Eye Hospital images are clinical data and are **not included**.

## My contribution

I coauthored this paper and worked on **preprocessing and dataset preparation**. The work was done with my research group and coauthors; see the paper for the full author list.

## Citation

If you use this code, please cite the paper (DOI above).

## Contact

SK Fahema Mahajabin · skfahemamahajabin@gmail.com · [Google Scholar](https://scholar.google.com/citations?user=EEUrbWwAAAAJ&hl=en) · [LinkedIn](https://www.linkedin.com/in/sk-fahema-mahajabin/)
