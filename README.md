# License Plate Detection and Recognition (Image)

Projet universitaire de vision par ordinateur : à partir d'une image de voiture, **détecter la plaque d'immatriculation** puis **reconnaître sa chaîne alphanumérique**, avec un pipeline classique et léger qui tourne entièrement sur **CPU**.

- **Dataset** : [Car License Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) (Kaggle, `andrewmvd/car-plate-detection`) : 433 images PNG, annotations Pascal VOC (XML), une classe `licence`.
- **Contrainte** : CPU uniquement (YOLOv8-nano, `imgsz=320`).
- **Explications pas à pas** (notions, exemples chiffrés, lecture des résultats) : [docs/explications.md](docs/explications.md).

## Auteures

- **Sara Hajdaoui** ([@Sara-hjd](https://github.com/Sara-hjd))
- **Marwa Khabarate** ([@marwa-khabarate](https://github.com/marwa-khabarate))

## Pipeline

```
image ─► [1] prétraitement ─► [2a] YOLOv8n ─► plaque ─► [2b] segmentation ─► caractères
            320x320 +              (CPU)        recadrée     (contours OpenCV)
            ouverture/fermeture                                     │
                                                                    ▼
             "AB123CD" ◄─ [4] inférence ◄─ [3] K-NN / SVM ◄─ features (pixels bruts | HOG)
```

| Phase | Contenu | Fichiers |
|---|---|---|
| **1. Prétraitement** | Redimensionnement en 320x320 (letterbox par défaut, ou étirement). Ouverture puis fermeture morphologique (OpenCV), appliquées surtout à la plaque binarisée en pleine résolution, avant la segmentation | `src/preprocessing.py` |
| **2. Extraction de caractéristiques** | (a) Détection de la plaque avec **YOLOv8-nano** (ultralytics, CPU, `imgsz=320`). (b) Segmentation des caractères de la plaque recadrée par **contours OpenCV** : niveaux de gris, binarisation adaptative (comparée à Otsu), `findContours`, filtrage par ratio hauteur/largeur et par aire, tri de gauche à droite | `src/convert_voc_to_yolo.py`, `src/train_detector.py`, `src/detect_plate.py`, `src/segment_chars.py` |
| **3. Apprentissage** | Classifieurs **K-NN** et **SVM** (scikit-learn) avec descripteurs **pixels bruts** (20x20, normalisés) ou **HOG** (skimage) | `src/features.py`, `src/train_classifier.py` |
| **4. Inférence** | Image → chaîne alphanumérique complète de la plaque | `src/recognize.py` |

## Arborescence

```
.
├── data/
│   ├── raw/          images/ + annotations/ Kaggle         (ignoré par git)
│   ├── yolo/         images/{train,val,test} labels/{train,val,test} data.yaml meta.json (ignoré)
│   ├── plates/       plaques recadrées en pleine résolution (ignoré)
│   └── chars/        segmented/<plaque>/NN.png + segmentation.json (ignoré)
├── annotations/      transcriptions de référence et transcriptions supplémentaires
├── docs/explications.md  explications détaillées de chaque étape
├── models/           poids YOLO et classifieurs SVM entraînés
├── notebooks/        exploration et démonstration
├── outputs/          métriques, figures de contrôle et prédictions
├── src/
│   ├── paths.py               chemins centraux
│   ├── download_dataset.py    téléchargement et organisation de data/raw
│   ├── preprocessing.py       resize 320x320 + ouverture/fermeture
│   ├── convert_voc_to_yolo.py VOC -> YOLO, découpage par groupes, data.yaml
│   ├── check_yolo_labels.py   vérification visuelle et numérique des labels
│   ├── train_detector.py      YOLOv8n (CPU)
│   ├── detect_plate.py        détection + recadrage pleine résolution
│   ├── segment_chars.py       segmentation des caractères (contours)
│   ├── features.py            pixels bruts + HOG
│   ├── train_classifier.py    K-NN et SVM sur caractères segmentés
│   ├── recognize.py           pipeline complet image -> texte
│   ├── evaluate_recognition.py évaluation des variantes de lecture
│   ├── plate_reader.py         SVM avec segmentations multiples
│   ├── onnx_plate_reader.py    OCR préentraîné sur CPU
│   └── line_ocr.py             seconde lecture avec détection des lignes
├── requirements.txt
└── README.md
```

## Installation

Ce dépôt reprend le travail initial du [dépôt de Sara Hajdaoui](https://github.com/Sara-hjd/License-Plate-Recognition), avec les améliorations du projet en commun. Les modèles entraînés et les résultats sont inclus. Les images Kaggle et les dossiers de calcul reproduisibles sont générés localement à partir du dataset.

Python 3.10 à 3.12 recommandé.

```bash
git clone https://github.com/marwa-khabarate/License-Plate-Recognition.git
cd License-Plate-Recognition
python3.11 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Sur une machine sans GPU, `pip` installe une version de PyTorch qui fonctionne sur CPU (macOS ARM : wheel standard). Sous Linux, pour éviter le téléchargement de CUDA :
> `pip install torch --index-url https://download.pytorch.org/whl/cpu` avant `pip install -r requirements.txt`.

## Interface graphique

L'interface de bureau permet de choisir une image, de lancer la détection et la lecture, de comparer l'image originale et l'image annotée, puis d'enregistrer le résultat. Elle fonctionne sur CPU et propose le SVM du sujet 6 ainsi que l'OCR amélioré.

```powershell
.\.venv\Scripts\python.exe -m src.gui
```

Pour ouvrir directement une image :

```powershell
.\.venv\Scripts\python.exe -m src.gui --image data/raw/images/Cars215.png
```

## Téléchargement du dataset

### Option A — API Kaggle (recommandée)

1. Sur kaggle.com : *Settings → API → Create New Token*, ce qui télécharge `kaggle.json`.
2. Placer le fichier :
   ```bash
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   ```
   (ou définir les variables d'environnement `KAGGLE_USERNAME` et `KAGGLE_KEY`).
3. Lancer :
   ```bash
   python -m src.download_dataset
   ```

Équivalent en ligne de commande : `kaggle datasets download -d andrewmvd/car-plate-detection -p data/raw --unzip`.

### Option B — sans identifiants

Le dataset est public. Si aucun identifiant Kaggle n'est trouvé, `python -m src.download_dataset` télécharge l'archive publique de façon anonyme. On peut aussi passer une archive téléchargée à la main :

```bash
python -m src.download_dataset --zip ~/Downloads/archive.zip
```

Le script range les fichiers dans `data/raw/images/` et `data/raw/annotations/`, puis vérifie qu'il y a bien 433 paires image/XML.

## Protocole d'évaluation par groupes

Les copies exactes et les images quasi identiques restent dans le même ensemble
(`train`, `val` ou `test`). La conversion crée `data/yolo/meta.json` et un manifeste
avec une image par groupe de test. Le détecteur repart des poids COCO. Le meilleur
checkpoint est choisi sur `val`, puis évalué une seule fois sur le manifeste de test.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.download_dataset
& $python -m src.convert_voc_to_yolo
& $python -m src.train_detector --epochs 20 --patience 8 --batch 8 --workers 0 --name plate_grouped --weights models/yolov8n_plate_grouped.pt
& $python -m src.train_detector --eval-only --split test --weights models/yolov8n_plate_grouped.pt
& $python -m src.evaluate_recognition train
& $python -m src.evaluate_recognition evaluate
```

Le CSV `annotations/plates_reference_additional.csv` complète les transcriptions du
dépôt. La lecture est évaluée à partir des images originales de test montrant une
seule plaque annotée et lisible en caractères latins ou chiffres. Le classifieur
apprend sur les recadrages Pascal VOC des groupes d'entraînement, avec une autre
binarisation lorsque le nombre de caractères empêche l'alignement. Une transcription
présente en validation ou en test est écartée de l'entraînement du classifieur.
La colonne `training_alignment` signale les contours dont l'alignement a été rejeté
après inspection visuelle.

Le rapport `outputs/detector_test_metrics.json` contient les scores de détection.
Le rapport `outputs/recognition_test_metrics.json` contient le texte attendu, le
texte prédit et les réussites intégrales sur les images transcrites.

### Résultats sur le test réservé

| Mesure | Résultat |
|---|---:|
| Détection sur 59 photos issues de 59 groupes | mAP50 = 0,751 ; mAP50-95 = 0,381 |
| Lecture complète sur les 28 photos transcrites du test | 7/28 |
| Caractères correctement lus sur les chaînes de longueur attendue | 101/141 |

Sur les 19 images de test dont le groupe et le texte étaient absents des
transcriptions historiques, le classifieur initial a lu 1 plaque entière.
Le classifieur réentraîné en a lu 5 avec le même détecteur YOLO.

```powershell
& $python -m src.recognize --image data/raw/images/Cars129.png --weights models/yolov8n_plate_grouped.pt --classifier models/svm_hog_grouped.joblib --out outputs/recognition_grouped.png
```

### Variante de lecture à six segmentations

Cette variante conserve le détecteur du protocole par groupes. Elle compare six
segmentations OpenCV et choisit une chaîne d'après les probabilités du SVM, la
concordance des segmentations et la longueur de la chaîne. Le SVM ajoute 288 glyphes
synthétiques de faible poids à ses caractères d'entraînement. Les réglages ont
été comparés sur 28 images de validation.

```powershell
& $python -m src.evaluate_recognition train --tuned
& $python -m src.evaluate_recognition evaluate --tuned --split val
& $python -m src.evaluate_recognition evaluate --tuned --split test
& $python -m src.recognize --image data/raw/images/Cars37.png --weights models/yolov8n_plate_grouped.pt --classifier models/svm_hog_tuned.joblib --out outputs/recognition_tuned.png
```

| Mesure | Segmentation initiale | Variante à six segmentations |
|---|---:|---:|
| Plaques entières en validation | 12/28 | 16/28 |
| Plaques entières sur le même test | 7/28 | 7/28 |
| Taux d'erreur par caractère sur le test | 29,3 % | 26,0 % |

Le taux d'erreur compte les substitutions, insertions et suppressions par
rapport au texte attendu, y compris lorsque les longueurs diffèrent.
Sur `Cars37.png`, la variante lit `FAST` alors que la première version lit
`IHPAS1`. Sur `Cars129.png`, elle confond le premier `O` avec un `0`.
Les deux variantes restent accessibles et leurs rapports portent des noms distincts.

### OCR préentraîné en option

Les deux modèles CCT v2 de [FastPlateOCR](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/)
s'exécutent sur CPU via ONNX Runtime. Cette option conserve YOLOv8n et baisse le
seuil de détection si la première passe ne trouve aucune plaque. Les poids OCR sont
téléchargés à la première exécution et leur empreinte est vérifiée.

```powershell
& $python -m pip install 'onnxruntime==1.32.0'
& $python -m src.evaluate_recognition evaluate --onnx-ocr --split val
& $python -m src.evaluate_recognition evaluate --onnx-ocr --split test
& $python -m src.recognize --onnx-ocr --image data/raw/images/Cars344.png --out outputs/recognition_onnx.png
```

Sur la validation, cette option lit **26/28** plaques entières. Sur les 28 photos de
test déjà utilisées lors des itérations précédentes, elle en lit **21/28** et
localise une plaque sur **28/28**. Le taux d'erreur de transcription passe de
26,0 % avec le SVM multivariant à **10,1 %**. Le rapport détaillé est
`outputs/recognition_test_onnx_metrics.json`.

#### Seconde détection pour les lectures incertaines

L'option `--refine-ocr` relance YOLO sur une zone agrandie autour de la première
détection et compare trois marges de recadrage. Elle combine le score de lecture
et la confiance de détection pour choisir le recadrage.

```powershell
& $python -m src.evaluate_recognition evaluate --onnx-ocr --refine-ocr --split val
& $python -m src.evaluate_recognition evaluate --onnx-ocr --refine-ocr --split test
& $python -m src.recognize --onnx-ocr --refine-ocr --image data/raw/images/Cars157.png --out outputs/recognition_onnx_refined.png
```

| Mesure | OCR préentraîné | Avec recadrage de secours |
|---|---:|---:|
| Plaques entières sur la validation | 26/28 | 27/28 |
| Plaques entières sur le même test | 21/28 | 22/28 |
| Erreurs de transcription sur les 208 caractères du test | 21 | 11 |
| Taux d'erreur par caractère sur le test | 10,1 % | 5,3 % |

Les deux rapports restent séparés dans `outputs/`. Sur `Cars157.png`, la seconde
détection récupère une plaque lisible et permet de lire `PTB557K`.

#### Seconde lecture avec détection des lignes

`--line-ocr` ajoute le lecteur anglais PP-OCRv5 et le détecteur de texte PP-OCRv4
distribués par [RapidOCR](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml).
Les poids sont téléchargés et vérifiés au premier lancement. Le pipeline compare
les transcriptions du recadrage complet et des zones de texte. Pour un préfixe
empilé ou une ligne inclinée, une correction doit être confirmée à deux échelles.

```powershell
& $python -m src.evaluate_recognition evaluate --onnx-ocr --refine-ocr --line-ocr --split val
& $python -m src.evaluate_recognition evaluate --onnx-ocr --refine-ocr --line-ocr --split test
& $python -m src.recognize --onnx-ocr --refine-ocr --line-ocr --image data/raw/images/Cars215.png --out outputs/recognition_onnx_line_Cars215.png
```

| Mesure | Avec recadrage de secours | Avec seconde lecture |
|---|---:|---:|
| Plaques entières sur la validation | 27/28 | 27/28 |
| Plaques entières sur les 28 photos suivies pendant les itérations | 22/28 | 28/28 |
| Erreurs de transcription sur les 208 caractères de ces photos | 11 | 0 |

Le rapport complet figure dans `outputs/recognition_test_onnx_refined_line_metrics.json`.
Les 28 photos ont servi à examiner et corriger les erreurs au fil des itérations.
Ce résultat mesure la régression sur ce lot, avec les poids externes indiqués.

Cette option utilise des poids OCR externes. L'absence de chevauchement entre
leur corpus d'entraînement et les photos Kaggle de ce projet n'a pas été vérifiée.
Le protocole SVM reste disponible pour l'évaluation du classifieur entraîné dans
le projet.

## Démonstration avec le détecteur historique

```bash
# 1. Données
python -m src.download_dataset

# 2. Prétraitement + conversion VOC -> YOLO (320x320, letterbox, split par groupes, seed 42)
python -m src.convert_voc_to_yolo
#    options : --resize-mode stretch | --morph-kernel 3 (noyau impair ; 1 = désactivé, défaut) | --val-ratio 0.2 | --seed 42

# 3. Vérification de la conversion (figure dans outputs/yolo_labels_check.png)
python -m src.check_yolo_labels --n 3

# (optionnel) aperçu du prétraitement seul
python -m src.preprocessing --input data/raw/images --output outputs/preprocessed --limit 10

# 4. Le modèle historique models/yolov8n_plate.pt est fourni pour la démonstration.
#    Il a été entraîné avec l'ancien découpage et ses scores sur le nouveau test
#    ne constituent pas une évaluation indépendante.

# 5. Détection + recadrage des plaques en pleine résolution (data/plates/<split>/)
python -m src.detect_plate --split val
python -m src.detect_plate --image chemin/vers/voiture.png

# 6. Segmentation des caractères (plaque agrandie à 200 px, seuillage adaptatif,
#    ouverture/fermeture 3x3, contours filtrés) -> data/chars/segmented/
python -m src.detect_plate --split all     # recadre les plaques des 433 images
python -m src.segment_chars                # + histogramme et galeries dans outputs/
python -m src.segment_chars --compare      # comparaison Otsu / adaptatif sur la référence
python -m src.segment_chars --plate data/plates/all/Cars0_0.png   # figure étape par étape

# 7. Classifieur de caractères sur les plaques de référence transcrites
python -m src.train_classifier --clf svm --features hog

# 8. Reconnaissance depuis une image originale
python -m src.recognize --image data/raw/images/Cars78.png --out outputs/recognition.png
```

### Choix de conception

- **Pas de morphologie sur les images 320x320 de YOLO** : à cette taille, une plaque fait ~20 px de haut. Une ouverture/fermeture 3x3 efface les traits des caractères (netteté de la zone plaque divisée par 3). La morphologie est donc appliquée à la plaque binarisée en pleine résolution, avant la segmentation. Les noyaux pairs sont interdits car ils décalent l'image.
- **Letterbox plutôt qu'étirement** : redimensionner en 320x320 sans conserver le ratio déforme les caractères, ce qui fausserait le filtrage par ratio hauteur/largeur de la segmentation. Le mode `stretch` reste disponible pour comparer.
- **Boîtes et images transformées ensemble** : les boîtes VOC subissent la même transformation (échelle + padding) que l'image, puis sont normalisées par 320. `data/yolo/meta.json` conserve les paramètres de chaque image pour faire l'opération inverse.
- **Recadrage de la plaque en pleine résolution** : à l'inférence, la boîte prédite à 320x320 est ramenée dans le repère de l'image originale (`inverse_transform_boxes`). Les caractères sont segmentés sur ce recadrage, plus net qu'un recadrage à 320 px.
- **Même prétraitement à l'entraînement et à l'inférence** : `preprocess_image` est la seule fonction utilisée dans les deux cas.

## Labels des caractères (phase 3)

Le dataset Kaggle annote uniquement la position des plaques. Le fichier
`annotations/plates_reference_sample.csv` fournit des transcriptions pour un petit
échantillon. Le classifieur apprend à partir des plaques d'entraînement pour lesquelles
la segmentation produit autant de caractères que la transcription. Les caractères
sont alors associés au texte dans l'ordre de lecture. Deux rotations légères
augmentent les caractères d'entraînement.

La séparation de l'entraînement et du test du classifieur se fait par image source.
Le rapport `outputs/classifier_svm_hog_metrics.json` présente la précision par caractère
sur les segmentations de la longueur attendue et compte les chaînes intégralement
correctes sur toutes les références de test. Pour utiliser d'autres transcriptions,
passer `--reference chemin/vers/plaques.csv` avec les colonnes `crop,text,n_chars`.

## État d'avancement

- [x] Structure du projet, dépendances, `.gitignore`
- [x] Téléchargement et organisation du dataset
- [x] Phase 1 : prétraitement (resize 320x320 + ouverture/fermeture)
- [x] Conversion VOC → YOLO + découpage par groupes + `data.yaml` + vérification
- [x] Phase 2a : entraînement et évaluation YOLOv8n, détection et recadrage des plaques
- [x] Phase 2b : segmentation des caractères (77 % des plaques de référence avec le bon nombre de caractères)
- [x] Regrouper les doublons pour le découpage train/val/test et réentraîner YOLO depuis COCO
- [x] Phase 3 : apprentissage sur l’échantillon transcrit, pixels bruts / HOG, K-NN / SVM
- [x] Phase 4 : reconnaissance de la plaque principale depuis une image originale
