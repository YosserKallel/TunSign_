"""
Script d'extraction des repères anatomiques (MediaPipe Hands) pour les 57 classes
du jeu de données Tunisian Sign Language (TunSL / TSL).

Corrections par rapport à la version initiale :
- Chemins relatifs portables via Path(__file__).resolve().parent.
- Lecture des images via PIL.Image.open (gère correctement les accents Unicode
  sous Windows comme le dossier 'métro', récupérant ainsi les 57 classes).
- Calcul des 130 caractéristiques partagé avec `demo.py` via `features.py`.
"""

import time
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image

from features import COLONNES_FEATURES, extraire_vecteur_caracteristiques


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    raw_dir = base_dir / "data" / "raw"
    data_dirs = list(raw_dir.rglob("Data"))
    if not data_dirs:
        raise FileNotFoundError(f"Dossier 'Data' introuvable dans {raw_dir}")
    data_dir = data_dirs[0]

    model_path = base_dir / "models" / "hand_landmarker.task"
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle MediaPipe introuvable : {model_path}")

    csv_path = base_dir / "data" / "landmarks.csv"
    processed_path = base_dir / "data" / "processed" / "landmarks.csv"
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.1,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    images = sorted(list(data_dir.rglob("*.jpg")))
    total_imgs = len(images)
    print(f"Total colonnes de caractéristiques : {len(COLONNES_FEATURES)}")
    print(f"Extraction des landmarks pour {total_imgs} images...")

    records = []
    non_detectes = 0
    start_time = time.time()

    for idx, img_path in enumerate(images):
        if (idx + 1) % 500 == 0 or idx == total_imgs - 1:
            elapsed = max(time.time() - start_time, 1e-6)
            fps = (idx + 1) / elapsed
            print(
                f"[{idx + 1}/{total_imgs}] {fps:.1f} img/s - non détectées : {non_detectes}",
                flush=True,
            )

        try:
            # PIL gère correctement les chemins accentués (ex: 'métro') sous Windows
            rgb_array = np.asarray(Image.open(img_path).convert("RGB"))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)
            result = detector.detect(mp_image)
        except Exception:
            non_detectes += 1
            continue

        # Si aucune main n'est détectée -> valeur manquante (ligne écartée)
        if not result.hand_landmarks:
            non_detectes += 1
            continue

        vecteur = extraire_vecteur_caracteristiques(result.hand_landmarks)

        record = {
            "chemin_image": str(img_path.relative_to(base_dir)),
            "categorie": img_path.parent.parent.name,
            "classe": img_path.parent.name,
        }
        for col_name, val in zip(COLONNES_FEATURES, vecteur):
            record[col_name] = float(val)
        records.append(record)

    detector.close()

    df_landmarks = pd.DataFrame(records)
    df_landmarks.to_csv(csv_path, index=False)
    df_landmarks.to_csv(processed_path, index=False)

    total_time = time.time() - start_time
    print(f"\nExtraction terminée en {total_time:.1f} secondes !")
    print(f"Images traitées avec succès : {len(df_landmarks)} / {total_imgs}")
    print(f"Classes représentées : {df_landmarks['classe'].nunique()}")
    print(f"Images rejetées (aucune main détectée) : {non_detectes}")
    print(f"Fichier sauvegardé dans : {csv_path}")


if __name__ == "__main__":
    main()
