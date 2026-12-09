# BQe-CNN Python research prototype

This is an independently implemented architecture **inspired by the published schematic**; it is not a faithful weight-for-weight reproduction of the original MATLAB model. Exact MATLAB layer configurations, weights, augmentation, splits and annotation protocols are not provided by the screenshots.
Published manuscript is located here: https://doi.org/10.1093/ijfood/vvag010. Serfa Juan et al. 2026. AI-based bread quality assessment using image processing techniques and developed BQe-CNN.
Representative dataset is located here: https://doi.org/10.15482/USDA.ADC/29251832. Serfa Juan et al. 2026. Data and Code From: AI-based bread quality assessment using image processing techniques and the developed BQe-CNN. Ag Data Commons Dataset. 

## Install on Windows
```
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python gui.py
```

## Dataset format
```
Bread_Dataset/
  Color/
    yellow/*.jpg
    dark_yellow/*.jpg
    slightly_yellow/*.jpg
    very_yellow/*.jpg
    creamy/*.jpg
    dull/*.jpg
    tan/*.jpg
    dark_tan/*.jpg
  Crumb_Score/
    4.5/*.jpg
    5/*.jpg
    5.5/*.jpg
    ...
```
Class folder names are used literally; crumb score folders may include other scores. Color and crumb training are independent. If the same bread samples have multiple photographs, split by sample/batch to avoid leakage (current script uses image-level stratified splits).

## Commands
```
python train.py --data Bread_Dataset/Color --out runs/color --epochs 75
python train.py --data Bread_Dataset/Crumb_Score --out runs/crumb --epochs 75
python predict.py --image sample.jpg --color-model runs/color/best_model.pt --crumb-model runs/crumb/best_model.pt --analyse
python analyse.py --image sample.jpg --outdir analysis --min-area 12
```

## Outputs
Training: best_model.pt, metrics.json, history.csv, learning_curve.png, confusion_matrix.png.
Prediction: class label and probability for each independent classifier.
Morphology: bread_mask.png, grayscale.png, median.png, threshold.png, pore_mask.png, sobel.png, canny.png, pore_overlay.png, histogram.png, pore_size_distribution.png, measurements.json, cells.json.

## Scientific cautions
* No training was performed on the published 3,673-image dataset; published 96% accuracy is **not** a Python result.
* Colour/crumb classes are classified using folder labels; the classifier does not directly regress fractional grain scores.
* The apparent 2D pore area fraction depends strongly on image ROI, lighting and segmentation threshold; it is not physical volume porosity or a C-Cell-equivalent output.
* The published PI is based on radius variance. This prototype uses equivalent-circle radii derived from pixel area; compare only after validating segmentation and the manuscript's units/definition.
* The published Fig. 5 schematic is insufficient to recreate every MATLAB layer; verify against original `.m` and supplementary files before calling it a replication.
* The paper mentions 75 epochs and ~10-minute MATLAB training. Python time depends on hardware and data.
* Validate results against human scores, C-Cell measurements, and an independent batch-held-out test set before research claims.
