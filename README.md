# Panta Doctor

Rice leaf image classification with a FastAPI backend and Telugu interface.

## Data and licensing

The local RiceLeafDiseaseBD directory contains the six-class original images. The matching Mendeley dataset is listed as CC BY 4.0. Credit the dataset authors and retain attribution when redistributing. Verify the local archive version against https://data.mendeley.com/datasets/86s4jzj2m4 before redistribution.

Requested Kaggle sources

- https://www.kaggle.com/datasets/najmulcse52/rice-leaf-datasets â€” listed CC0
- https://www.kaggle.com/datasets/rahult25/multiclass-rice-leaf-disease-image-dataset â€” listed CC BY-SA 4.0, Rahul T

## Run locally

Use Python 3.12 in a virtual environment. The required PyTorch checkpoints, ranking model, rejection filter, guides and Telugu audio are included.

```sh
python -m pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 7860
```

Open [Panta Doctor](http://localhost:7860). Check [server health](http://localhost:7860/health). The browser uses experimental comparisons. Confirmed diagnoses are disabled. Weather needs an internet connection and sends the selected coordinates to Open-Meteo.

Run `python -m pytest tests -q` to check the app. See [evaluation results](reports/scanner_status.md) for limitations and [RiceyLeafDisease credits](data/external/RiceyLeafDisease/ATTRIBUTION.md) for the additional dataset.

## Development

Raw datasets, personal photos, labels and feature caches are excluded. Training and evaluation scripts expect local datasets and may need paths adjusted in training/config.yaml. Preparation replaces the processed folder. Keep field photos separate. Create data/real_test/images and data/real_test/labels.csv with the header `filename,disease,confirmed_by,date,notes` for local review. Run `python training/evaluate_scanner.py` with the server running for the current scanner.
