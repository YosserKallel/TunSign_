"""
Démo temps réel TunSign — Traducteur de la Langue des Signes Tunisienne (TSL / TunSL).

Fonctionnalités :
- Utilise exactement le même module `features.py` (130 caractéristiques) que l'entraînement.
- Mode MediaPipe VIDEO (suivi fluide des mains d'une image à l'autre) + dessin du squelette 21 points.
- Prédiction rapide (n_jobs=1), affichage du taux de confiance (%) et lissage temporel (vote sur 5 images).
- Constructeur de phrase en direct :
    [ESPACE]    Ajouter le signe reconnu à la phrase
    [RETOUR]    Effacer le dernier mot
    [C]         Vider la phrase
    [Q] / [ESC] Quitter
- Mode test sur image statique : `python demo.py --image chemin/vers/image.jpg`
"""

import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image

from features import extraire_vecteur_caracteristiques

# Connexions anatomiques des 21 points d'une main MediaPipe (pour le dessin du squelette)
CONNEXIONS_MAIN = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Pouce
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Majeur
    (9, 13), (13, 14), (14, 15), (15, 16), # Annulaire
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Auriculaire + paume
]

SEUIL_CONFIANCE = 0.45
TAILLE_LISSAGE = 5


def charger_artefacts(base_dir: Path):
    """Charge le modèle, le scaler et le LabelEncoder sauvegardés à l'Étape 7."""
    dossier_modeles = base_dir / "models"
    modele = joblib.load(dossier_modeles / "tunsign_model.joblib")
    scaler = joblib.load(dossier_modeles / "standard_scaler.joblib")
    encodeur = joblib.load(dossier_modeles / "label_encoder.joblib")
    if hasattr(modele, "n_jobs"):
        modele.n_jobs = 1
    return modele, scaler, encodeur


def predire_signe(vecteur: np.ndarray, modele, scaler, encodeur):
    """Retourne (nom_signe, confiance, top3_list)."""
    x_scaled = scaler.transform(vecteur.reshape(1, -1))
    if hasattr(modele, "predict_proba"):
        probas = modele.predict_proba(x_scaled)[0]
        indices_top = np.argsort(probas)[::-1][:3]
        top3 = [(str(encodeur.inverse_transform([i])[0]), float(probas[i])) for i in indices_top]
        return top3[0][0], top3[0][1], top3
    code = int(modele.predict(x_scaled)[0])
    nom = str(encodeur.inverse_transform([code])[0])
    return nom, 1.0, [(nom, 1.0)]


def dessiner_squelette_miroir(image_miroir: np.ndarray, hand_landmarks_list) -> None:
    """Dessine les 21 repères anatomiques sur l'image affichée en miroir (x -> 1 - x)."""
    h, w = image_miroir.shape[:2]
    for main in hand_landmarks_list:
        points_px = [(int((1.0 - pt.x) * w), int(pt.y * h)) for pt in main]
        for a, b in CONNEXIONS_MAIN:
            cv2.line(image_miroir, points_px[a], points_px[b], (0, 220, 255), 2)
        for px, py in points_px:
            cv2.circle(image_miroir, (px, py), 4, (0, 255, 100), -1)


def tester_sur_image(chemin_image: Path, base_dir: Path) -> None:
    """Teste le pipeline complet sur une image statique (sans webcam)."""
    modele, scaler, encodeur = charger_artefacts(base_dir)
    model_task = base_dir / "models" / "hand_landmarker.task"
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_task)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.2,
    )
    detecteur = vision.HandLandmarker.create_from_options(options)

    t0 = time.perf_counter()
    rgb = np.asarray(Image.open(chemin_image).convert("RGB"))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    resultat = detecteur.detect(mp_image)
    detecteur.close()

    if not resultat.hand_landmarks:
        print(f"Aucune main détectée sur : {chemin_image}")
        return

    vecteur = extraire_vecteur_caracteristiques(resultat.hand_landmarks)
    t_cls = time.perf_counter()
    nom, conf, top3 = predire_signe(vecteur, modele, scaler, encodeur)
    dt_cls = (time.perf_counter() - t_cls) * 1000.0
    dt_tot = (time.perf_counter() - t0) * 1000.0

    print(f"Image : {chemin_image}")
    print(f"Mains détectées : {len(resultat.hand_landmarks)}")
    print(f"Prédiction : {nom} (confiance : {conf * 100:.1f}%)")
    print("Top 3 :", ", ".join(f"{lbl} ({p*100:.1f}%)" for lbl, p in top3))
    print(f"Latence classifieur : {dt_cls:.1f} ms | Total (MediaPipe + ML) : {dt_tot:.1f} ms")


def lancer_webcam(base_dir: Path, camera_index: int = 0) -> None:
    """Lance la reconnaissance en direct sur webcam avec HUD et constructeur de phrase."""
    modele, scaler, encodeur = charger_artefacts(base_dir)
    model_task = base_dir / "models" / "hand_landmarker.task"

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_task)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    detecteur = vision.HandLandmarker.create_from_options(options)

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        detecteur.close()
        raise RuntimeError(
            "Impossible d'ouvrir la webcam. Vérifiez qu'aucune autre application ne l'utilise "
            "ou testez sur une image avec : python demo.py --image <chemin.jpg>"
        )

    historique_predictions: deque[str] = deque(maxlen=TAILLE_LISSAGE)
    phrase: list[str] = []
    signe_stable = ""
    confiance_actuelle = 0.0
    top3_actuel: list[tuple[str, float]] = []
    start_ms = time.perf_counter() * 1000.0
    last_ts = -1

    print("TunSign Webcam actif | [ESPACE]=Ajouter mot  [RETOUR]=Effacer  [C]=Vider  [Q]=Quitter")

    try:
        while True:
            ok, image_bgr = camera.read()
            if not ok:
                break

            t_frame = time.perf_counter()
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

            # Horodatage strictement croissant requis par MediaPipe VIDEO mode
            ts_ms = int(time.perf_counter() * 1000.0 - start_ms)
            if ts_ms <= last_ts:
                ts_ms = last_ts + 1
            last_ts = ts_ms

            resultat = detecteur.detect_for_video(mp_image, ts_ms)

            # Affichage miroir uniquement pour le confort de l'utilisateur
            affichage = cv2.flip(image_bgr, 1)
            h, w = affichage.shape[:2]

            if resultat.hand_landmarks:
                dessiner_squelette_miroir(affichage, resultat.hand_landmarks)
                vecteur = extraire_vecteur_caracteristiques(resultat.hand_landmarks)
                nom, conf, top3_actuel = predire_signe(vecteur, modele, scaler, encodeur)
                confiance_actuelle = conf

                if conf >= SEUIL_CONFIANCE:
                    historique_predictions.append(nom)
                    signe_stable = Counter(historique_predictions).most_common(1)[0][0]
                else:
                    signe_stable = ""
            else:
                historique_predictions.clear()
                signe_stable = ""
                confiance_actuelle = 0.0
                top3_actuel = []

            latence_ms = (time.perf_counter() - t_frame) * 1000.0

            # Bandeau supérieur : prédiction + confiance + latence
            cv2.rectangle(affichage, (0, 0), (w, 85), (25, 25, 25), -1)
            if signe_stable:
                texte_haut = f"Signe : {signe_stable}  ({confiance_actuelle * 100:.0f}%)"
                couleur_texte = (0, 255, 120)
            elif resultat.hand_landmarks:
                texte_haut = f"Main detectee (confiance faible : {confiance_actuelle * 100:.0f}%)"
                couleur_texte = (0, 200, 255)
            else:
                texte_haut = "Montrez un signe face a la camera..."
                couleur_texte = (200, 200, 200)

            cv2.putText(affichage, texte_haut, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, couleur_texte, 2)

            if top3_actuel:
                resume_top3 = "Top 3 : " + " | ".join(f"{lbl} {p*100:.0f}%" for lbl, p in top3_actuel)
                cv2.putText(affichage, resume_top3, (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)

            cv2.putText(
                affichage,
                f"{latence_ms:.0f} ms",
                (w - 95, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (180, 230, 255),
                2,
            )

            # Bandeau inférieur : phrase construite + raccourcis clavier
            cv2.rectangle(affichage, (0, h - 70), (w, h), (25, 25, 25), -1)
            texte_phrase = "Phrase : " + (" ".join(phrase[-8:]) if phrase else "(appuyez sur ESPACE pour ajouter)")
            cv2.putText(affichage, texte_phrase, (16, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(
                affichage,
                "[ESPACE] Ajouter  |  [RETOUR] Effacer  |  [C] Vider  |  [Q] Quitter",
                (16, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (170, 170, 170),
                1,
            )

            cv2.imshow("TunSign - Reconnaissance TSL en temps reel", affichage)

            touche = cv2.waitKey(1) & 0xFF
            if touche in (ord("q"), ord("Q"), 27):
                break
            elif touche == ord(" ") and signe_stable:
                phrase.append(signe_stable)
            elif touche == 8 and phrase:  # Backspace
                phrase.pop()
            elif touche in (ord("c"), ord("C")):
                phrase.clear()
    finally:
        camera.release()
        cv2.destroyAllWindows()
        detecteur.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="TunSign — Reconnaissance de la Langue des Signes Tunisienne")
    parser.add_argument("--image", type=str, default=None, help="Chemin d'une image .jpg à tester sans webcam")
    parser.add_argument("--camera", type=int, default=0, help="Index de la webcam (défaut : 0)")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    if args.image:
        tester_sur_image(Path(args.image), base_dir)
    else:
        lancer_webcam(base_dir, camera_index=args.camera)


if __name__ == "__main__":
    main()
