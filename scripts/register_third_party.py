"""Etape 0 : telecharge (sources officielles uniquement) et enregistre les composants tiers.

Produit configs/third_party_manifest.json (nom, URL exacte, date, taille, SHA-256, licences)
et genere la section « Composants tiers » dans evaluation_report.md et etat_v1.md
(table construite par le code : aucun hash ecrit a la main).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "third_party"
W = TP / "weights"
MANIFEST = ROOT / "configs" / "third_party_manifest.json"
START, END = "<!-- THIRD_PARTY:START -->", "<!-- THIRD_PARTY:END -->"

GD = "https://drive.google.com/uc?id="
FIDIP_FOLDER = "https://drive.google.com/drive/folders/108P-1SnTqaj3xNtjYZ1o7T8z6UvUYuiC"
INF_FOLDER = "https://drive.google.com/drive/folders/1sSBXbRmYWVQ3cOF-qNN7aSWRE_L02EYh"
NC_CODE = "Licence non clarifiee (aucun fichier LICENSE ; README : « non-commercial only »)"
NC_WEIGHTS = "Licence non clarifiee (aucun fichier de licence pour les poids ; README depot : « non-commercial only »)"
NC_WEIGHTS_MIT = "Licence non clarifiee (aucun fichier de licence pour les poids ; code sous MIT, datasets README : « non-commercial »)"
NC_WEIGHTS_AIR = "Licence non clarifiee (non precisee sur la page des checkpoints ; code sous MIT)"

# (id, nom, chemin local, URL exacte, licence code, licence poids, remarque)
WEIGHTS = [
    ("fidip_hrnet", "hrnet_fidip.pth (FiDIP, HRNet-W48)", W / "hrnet_fidip.pth", GD + "19tBMoVS8wTza7VqVfPc6KBQ_POPAEIqb",
     NC_CODE, NC_WEIGHTS, f"Dossier officiel : {FIDIP_FOLDER}"),
    ("fidip_mobile", "mobile_fidip.pth (FiDIP, Pose-MobileNet)", W / "mobile_fidip.pth", GD + "1aHaBwO3XBYtFXI7cDMRIzMWRffIJzrQU",
     NC_CODE, NC_WEIGHTS, f"Dossier officiel : {FIDIP_FOLDER}"),
    ("infanface_r90jt", "hrnet-r90jt.pth (InfAnFace, modele infantile)", W / "hrnet-r90jt.pth", GD + "1hWW6rd5wmUAhXekmDh9ds0p8tvh-rPsv",
     "MIT (fichier `license`, © 2022 Sarah Ostadabbas)", NC_WEIGHTS_MIT, f"Dossier officiel : {INF_FOLDER}"),
    ("infanface_hrnet_ref", "hrnet.pth (HRNet de reference, 300-W, ACLab)", W / "hrnet.pth", GD + "1X_87ILeLKeg-IvEYb5LTB5lHataOo4jG",
     "MIT (fichier `license`, © 2022 Sarah Ostadabbas)", NC_WEIGHTS_MIT, f"Dossier officiel : {INF_FOLDER}"),
]
# Fichiers deja presents (git clone ou telechargement precedent) : (id, nom, chemin, URL, licence code, licence poids, remarque)
LOCAL = [
    ("deepphys_air400", "DeepPhys_Deep_Body_best.pth (AIR-400)", TP / "air-400/checkpoints/DeepPhys_Deep_Body_best.pth",
     "https://coe.northeastern.edu/Research/AClab/AIR-400/Model%20Checkpoints/DeepPhys_Deep_Body_best.pth",
     "MIT (LICENSE du depot, © 2025 snowclipsed)", NC_WEIGHTS_AIR,
     "Poids des auteurs, non evalue de facon independante (pli de validation croisee non documente)"),
    ("yolov8m", "yolov8m.pt (detecteur de corps)", TP / "air-400/roi_detectors/yolov8m.pt",
     "https://coe.northeastern.edu/Research/AClab/AIR-400/ROI%20Detectors/yolov8m.pt",
     "AGPL-3.0 (Ultralytics)", "AGPL-3.0 (poids Ultralytics heberges par les auteurs d'AIR-400)",
     "Non charge par defaut en v1 ; a signaler a l'encadrant (AGPL-3.0)"),
    ("yolov8n_face", "yolov8n-face.pt (detecteur de visage)", TP / "air-400/roi_detectors/yolov8n-face.pt",
     "https://coe.northeastern.edu/Research/AClab/AIR-400/ROI%20Detectors/yolov8n-face.pt",
     "Licence non clarifiee", "Licence non clarifiee (origine non documentee dans le README d'AIR-400)",
     "Non charge par defaut en v1 ; ne pas utiliser sans clarification de la licence"),
    ("posture_2d", "kpts_ckpt.pth (posture 2D, 4 classes)", TP / "Infant-Posture-Estimation/ckpts/2D_pose_based_model/kpts_ckpt.pth",
     "https://github.com/ostadabbas/Infant-Posture-Estimation/blob/{commit_posture}/ckpts/2D_pose_based_model/kpts_ckpt.pth",
     NC_CODE, NC_WEIGHTS, "Classes : Supine, Prone, Sitting, Standing (pas de classe « cote ») ; checkpoint contient epoch=399, acc=87.0"),
    ("posture_3d", "kpts_ckpt.pth (posture 3D, 4 classes)", TP / "Infant-Posture-Estimation/ckpts/3D_pose_based_model/kpts_ckpt.pth",
     "https://github.com/ostadabbas/Infant-Posture-Estimation/blob/{commit_posture}/ckpts/3D_pose_based_model/kpts_ckpt.pth",
     NC_CODE, NC_WEIGHTS, "Necessite des poses 3D (HW-HuP) : hors perimetre v1"),
    ("yolo11n_pose", "yolo11n-pose.pt (YOLO11n-Pose COCO, comparaison)", W / "yolo11n-pose.pt",
     "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-pose.pt",
     "AGPL-3.0 (Ultralytics)", "AGPL-3.0 (Ultralytics)", "Alternative de repli COCO, utilisee uniquement en comparaison (etape 1)"),
]
REPOS = [
    ("air-400", "https://github.com/michaelwwan/air-400", "MIT (fichier LICENSE)"),
    ("Infant-Pose-Estimation", "https://github.com/ostadabbas/Infant-Pose-Estimation", NC_CODE),
    ("Infant-Posture-Estimation", "https://github.com/ostadabbas/Infant-Posture-Estimation", NC_CODE),
    ("Infant-Facial-Landmark", "https://github.com/ostadabbas/Infant-Facial-Landmark-Detection-and-Tracking", "MIT (fichier license)"),
]
DATASETS = [
    ("SyRIP", "https://coe.northeastern.edu/Research/AClab/SyRIP/", "Licence non clarifiee (README : non-commercial only, condition ACLab)"),
    ("InfAnFace", "https://coe.northeastern.edu/Research/AClab/InfAnFace/InfAnFace.zip", "Licence non clarifiee (README : non-commercial only, condition ACLab)"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def iso_mtime(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds")


def pkg_license(name: str) -> str:
    try:
        m = md.metadata(name)
        return (m.get("License-Expression") or m.get("License") or "n/a").split("\n")[0][:80] + f" (v{md.version(name)})"
    except md.PackageNotFoundError:
        return "non installe"


def entry(cid, name, path, url, lic_code, lic_w, note, downloaded_now):
    ok = path.is_file()
    return {
        "id": cid, "nom": name, "chemin": str(path.relative_to(ROOT)).replace("\\", "/"), "url": url,
        "date_utc": (datetime.now(timezone.utc).isoformat(timespec="seconds") if downloaded_now else iso_mtime(path)) if ok else None,
        "taille_octets": path.stat().st_size if ok else None,
        "sha256": sha256(path) if ok else None,
        "licence_code": lic_code, "licence_poids": lic_w, "remarque": note,
        "present": ok,
    }


def render(m: dict) -> str:
    L = [START, "", "## Composants tiers (poids des auteurs, évalués par nous — jamais « notre modèle »)", "",
         f"_Généré par `scripts/register_third_party.py` le {m['genere_utc']} à partir de `configs/third_party_manifest.json` (aucun hash saisi à la main)._", "",
         "### Poids", "", "| Composant | URL exacte | Date (UTC) | Taille (Mo) | SHA-256 | Licence code | Licence poids | Remarque |", "|---|---|---|---:|---|---|---|---|"]
    for e in m["poids"]:
        mo = f"{e['taille_octets'] / 1e6:.2f}" if e["present"] else "ABSENT"
        L.append(f"| {e['nom']} | {e['url']} | {e['date_utc']} | {mo} | `{e['sha256']}` | {e['licence_code']} | {e['licence_poids']} | {e['remarque']} |")
    L += ["", "### Dépôts de code (commit figé)", "", "| Dépôt | URL | Commit | Licence |", "|---|---|---|---|"]
    for r in m["depots"]:
        L.append(f"| {r['nom']} | {r['url']} | `{r['commit']}` | {r['licence']} |")
    L += ["", "### Jeux de données d'évaluation", "", "| Jeu | URL | Licence |", "|---|---|---|"]
    for d in m["datasets"]:
        L.append(f"| {d['nom']} | {d['url']} | {d['licence']} |")
    L += ["", "### Points à signaler à l'encadrant (aucune conclusion juridique)", "",
          f"- **Ultralytics (YOLO) : licence AGPL-3.0.** Paquet installé : {m['ultralytics']}. Utilisé par le détecteur de corps `yolov8m.pt` d'AIR-400.",
          "- **Demande de brevet US 2024/0193809 A1** (« Infant 2D pose estimation and posture detection system », Northeastern University, inventeurs S. Ostadabbas, X. Huang, N. Fu, S. Liu), portant sur le système de pose et de posture du bébé (FiDIP / classification de posture). Existence confirmée par recherche web ; statut (délivré ou non) non vérifié par nous.",
          "- **Dépôts FiDIP et posture** : aucun fichier de licence ; README « non-commercial purpose only ».",
          "- **`yolov8n-face.pt`** : origine et licence non documentées.",
          "- **Exclu volontairement** : `MMInfant-HRNet-R90JT` (Hugging Face), réentraînement différent de celui des auteurs.",
          "", END, ""]
    return "\n".join(L)


def inject(path: Path, block: str) -> None:
    txt = path.read_text(encoding="utf-8")
    if START in txt and END in txt:
        txt = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", lambda _: block, txt, flags=re.S)
    else:
        txt = txt.rstrip() + "\n\n" + block
    path.write_text(txt, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--write-docs", action="store_true")
    a = ap.parse_args()

    downloaded_ids: set[str] = set()
    if not a.no_download:
        import gdown
        W.mkdir(parents=True, exist_ok=True)
        for cid, name, path, url, *_ in WEIGHTS:
            if not path.is_file():
                print(f"Telechargement {name} ...", flush=True)
                gdown.download(url=url, output=str(path), quiet=True, use_cookies=False)
                downloaded_ids.add(cid)

    commits = {n: git_head(TP / n) for n, *_ in REPOS}
    poids = [entry(i, n, p, u, lc, lw, r, False) for i, n, p, u, lc, lw, r in LOCAL]
    poids = [dict(e, url=e["url"].format(commit_posture=commits["Infant-Posture-Estimation"])) for e in poids]
    poids += [entry(i, n, p, u, lc, lw, r, i in downloaded_ids) for i, n, p, u, lc, lw, r in WEIGHTS]
    m = {
        "genere_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "poids": poids,
        "depots": [{"nom": n, "url": u, "commit": commits[n], "licence": lic} for n, u, lic in REPOS],
        "datasets": [{"nom": n, "url": u, "licence": lic} for n, u, lic in DATASETS],
        "ultralytics": pkg_license("ultralytics"),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    block = render(m)
    print(block)
    if a.write_docs:
        inject(ROOT / "reports_air" / "evaluation_report.md", block)
        inject(ROOT / "docs" / "etat_v1.md", block)
        print("Sections « Composants tiers » ecrites dans evaluation_report.md et etat_v1.md")
    missing = [e["nom"] for e in poids if not e["present"]]
    if missing:
        print("ABSENTS :", missing, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
