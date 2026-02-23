# API_KEY = "AIzaSyBUFHRDjCM_7ofMkZvYc8nzBT55987fsCE"
# MODEL_ID = os.environ.get("LANGEXTRACT_MODEL", "gemini-2.0-flash")

#!/usr/bin/env python3
"""
run_test.py — Test de benchmark pour LangExtract v1.1.1
Extrait les informations d'un contrat de crédit (texte brut) via LangExtract,
puis compare les résultats aux réponses attendues (correct_outputs.json).
"""

import json
import os
import re
import sys
import textwrap
import time

import langextract as lx
from langextract.core import exceptions as lx_exceptions

from utils import compare_json

# ---------------------------------------------------------------------------
# Fonctions utilitaires
# ---------------------------------------------------------------------------

def _to_number(val):
    """Convertit une valeur en int ou float si possible."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return val
    try:
        s = str(val).replace(" ", "").replace(",", ".")
        return int(s) if "." not in s else float(s)
    except (ValueError, TypeError):
        return None


def _parse_pct(text: str):
    """Extrait un pourcentage d'une chaîne comme '3,25%' ou '15%'."""
    m = re.search(r"(\d+[.,]?\d*)\s*%", text)
    if m:
        return float(m.group(1).replace(",", "."))
    return None


def _parse_ratio(text: str):
    """Extrait un ratio d'une chaîne comme '4.50:1' ou '4,00:1'."""
    m = re.search(r"(\d+[.,]?\d*)\s*:\s*1", text)
    if m:
        return float(m.group(1).replace(",", "."))
    return None


def _parse_maturite(text: str):
    """Extrait une maturité en mois depuis un texte comme '84 mois'."""
    m = re.search(r"(\d+)\s*mois", text)
    if m:
        return int(m.group(1))
    return None


def _parse_montant(text: str):
    """Extrait un montant depuis un texte comme '250 000 000' ou '10 000 000'."""
    m = re.search(r"([\d][\d\s.,]*[\d])", text)
    if m:
        s = m.group(1).replace(" ", "").replace(".", "").replace(",", "")
        try:
            return int(s)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INPUT_FILE = os.path.join(DATA_DIR, "test_datas.txt")
EXPECTED_FILE = os.path.join(DATA_DIR, "correct_outputs.json")

API_KEY = "AIzaSyBUFHRDjCM_7ofMkZvYc8nzBT55987fsCE"
MODEL_ID = os.environ.get("LANGEXTRACT_MODEL", "gemini-2.5-flash")

MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 60

if not API_KEY:
    sys.exit("❌  Variable d'environnement LANGEXTRACT_API_KEY (ou GEMINI_API_KEY) non définie.")

# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    raw_text = f.read()

with open(EXPECTED_FILE, "r", encoding="utf-8") as f:
    expected_output = json.load(f)

# ---------------------------------------------------------------------------
# Prompt & exemples pour LangExtract
# ---------------------------------------------------------------------------
prompt_description = textwrap.dedent("""\
    Tu es un analyste financier spécialisé en crédit syndiqué.
    À partir du contrat de crédit fourni, extrais les informations clés.
    Pour chaque information, utilise le texte EXACT du document.
    Les classes d'extraction sont :
    - nom_projet : le nom de code du projet
    - emprunteur : la raison sociale de l'emprunteur
    - agent : la raison sociale de l'agent
    - facilite : chaque tranche de crédit (attributs: nom, montant, devise, type, maturite_mois)
    - marge_initiale : la marge initiale en pourcentage
    - covenant_levier : le ratio de levier max (attributs: annee, ratio)
    - covenant_couverture : le ratio min de couverture des intérêts
    - plafond_retraitements : le plafond de retraitements EBITDA en %
    - seuil_defaut_croise : le seuil du défaut croisé (attributs: montant, devise)
""")

EXAMPLE_TEXT = (
    'CONTRAT — PROJET "ALPHA"\n'
    "Emprunteur : ACME Corp SAS. Agent : BNP Paribas S.A.\n"
    "Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.\n"
    "Marge initiale : 2,50%.\n"
    "Levier max 2026 : 5.00:1. Levier max 2027 : 4.50:1.\n"
    "Couverture intérêts min : 3.00:1.\n"
    "Plafond retraitements EBITDA : 10%.\n"
    "Seuil défaut croisé : 5 000 000 EUR."
)

examples = [
    lx.data.ExampleData(
        text=EXAMPLE_TEXT,
        extractions=[
            lx.data.Extraction(
                extraction_class="nom_projet",
                extraction_text="ALPHA",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="emprunteur",
                extraction_text="ACME Corp SAS",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="agent",
                extraction_text="BNP Paribas S.A.",
                attributes={},
            ),
            lx.data.Extraction(
                extraction_class="facilite",
                extraction_text="Tranche A : 100 000 000 EUR, Prêt à Terme, maturité 60 mois.",
                attributes={
                    "nom": "Tranche A",
                    "montant": 100000000,
                    "devise": "EUR",
                    "type": "Prêt à Terme",
                    "maturite_mois": 60,
                },
            ),
            lx.data.Extraction(
                extraction_class="marge_initiale",
                extraction_text="2,50%",
                attributes={"valeur": 2.50},
            ),
            lx.data.Extraction(
                extraction_class="covenant_levier",
                extraction_text="Levier max 2026 : 5.00:1",
                attributes={"annee": 2026, "ratio": 5.0},
            ),
            lx.data.Extraction(
                extraction_class="covenant_levier",
                extraction_text="Levier max 2027 : 4.50:1",
                attributes={"annee": 2027, "ratio": 4.5},
            ),
            lx.data.Extraction(
                extraction_class="covenant_couverture",
                extraction_text="3.00:1",
                attributes={"ratio": 3.0},
            ),
            lx.data.Extraction(
                extraction_class="plafond_retraitements",
                extraction_text="10%",
                attributes={"valeur": 10.0},
            ),
            lx.data.Extraction(
                extraction_class="seuil_defaut_croise",
                extraction_text="5 000 000 EUR",
                attributes={"montant": 5000000, "devise": "EUR"},
            ),
        ],
    )
]

# ---------------------------------------------------------------------------
# Extraction via LangExtract (avec retry pour le rate-limiting)
# ---------------------------------------------------------------------------
print("=" * 72)
print(f"  LangExtract v1.1.1 — Benchmark Test")
print(f"  Modèle : {MODEL_ID}")
print("=" * 72)

result = None
elapsed = 0.0

for attempt in range(1, MAX_RETRIES + 1):
    print(f"\n⏳  Extraction en cours (tentative {attempt}/{MAX_RETRIES}) …")
    start_time = time.time()
    try:
        result = lx.extract(
            text_or_documents=raw_text,
            prompt_description=prompt_description,
            examples=examples,
            model_id=MODEL_ID,
            api_key=API_KEY,
            extraction_passes=1,
        )
        elapsed = time.time() - start_time
        print(f"✅  Extraction terminée en {elapsed:.2f}s")
        break
    except lx_exceptions.InferenceRuntimeError as e:
        elapsed = time.time() - start_time
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            if attempt < MAX_RETRIES:
                print(
                    f"⚠️   Rate-limit atteint après {elapsed:.2f}s. "
                    f"Attente de {RETRY_WAIT_SECONDS}s avant de réessayer …"
                )
                time.sleep(RETRY_WAIT_SECONDS)
            else:
                print(f"❌  Rate-limit atteint. Nombre max de tentatives épuisé.")
                sys.exit(1)
        else:
            print(f"❌  Erreur LangExtract : {e}")
            sys.exit(1)

if result is None:
    print("❌  Aucun résultat obtenu.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Reconstruction du JSON structuré à partir des extractions atomiques
# ---------------------------------------------------------------------------
predicted_output = {
    "nom_projet": None,
    "emprunteur": None,
    "agent": None,
    "facilites": [],
    "marge_initiale_pct": None,
    "covenants": {
        "levier_max_2026": None,
        "levier_max_2027": None,
        "couverture_interets_min": None,
        "plafond_retraitements_ebitda_pct": None,
    },
    "seuil_defaut_croise": {"montant": None, "devise": None},
}

print("\n📋  Extractions brutes reçues :")
for i, ext in enumerate(result.extractions):
    cls = ext.extraction_class
    txt = ext.extraction_text[:100]
    attrs = ext.attributes
    print(f"  [{i}] class={cls!r:<28} text={txt!r}")
    if attrs:
        print(f"       attrs={attrs}")

    # --- Mapping vers la structure JSON attendue ---

    if cls == "nom_projet":
        predicted_output["nom_projet"] = ext.extraction_text.strip().strip('"')

    elif cls == "emprunteur":
        predicted_output["emprunteur"] = ext.extraction_text.strip()

    elif cls == "agent":
        predicted_output["agent"] = ext.extraction_text.strip()

    elif cls == "facilite":
        # Récupérer depuis les attributs, avec fallback sur le texte brut
        fac_text = ext.extraction_text

        montant = _to_number(attrs.get("montant"))
        if montant is None:
            montant = _parse_montant(fac_text)

        maturite = _to_number(attrs.get("maturite_mois"))
        if maturite is None:
            maturite = _parse_maturite(fac_text)

        fac = {
            "nom": attrs.get("nom", ""),
            "montant": montant,
            "devise": attrs.get("devise", ""),
            "type": attrs.get("type", ""),
            "maturite_mois": maturite,
        }
        predicted_output["facilites"].append(fac)

    elif cls == "marge_initiale":
        val = _to_number(attrs.get("valeur"))
        if val is None:
            val = _parse_pct(ext.extraction_text)
        predicted_output["marge_initiale_pct"] = val

    elif cls == "covenant_levier":
        annee = _to_number(attrs.get("annee"))
        ratio = _to_number(attrs.get("ratio"))
        # Fallback : extraire le ratio depuis le texte brut
        if ratio is None:
            ratio = _parse_ratio(ext.extraction_text)
        if annee is not None and ratio is not None:
            annee = int(annee)
            if annee == 2026:
                predicted_output["covenants"]["levier_max_2026"] = ratio
            elif annee == 2027:
                predicted_output["covenants"]["levier_max_2027"] = ratio

    elif cls == "covenant_couverture":
        val = _to_number(attrs.get("ratio"))
        if val is None:
            val = _parse_ratio(ext.extraction_text)
        predicted_output["covenants"]["couverture_interets_min"] = val

    elif cls == "plafond_retraitements":
        val = _to_number(attrs.get("valeur"))
        if val is None:
            val = _parse_pct(ext.extraction_text)
        predicted_output["covenants"]["plafond_retraitements_ebitda_pct"] = val

    elif cls == "seuil_defaut_croise":
        montant = _to_number(attrs.get("montant"))
        if montant is None:
            montant = _parse_montant(ext.extraction_text)
        devise = attrs.get("devise", "")
        if not devise:
            # Fallback : chercher le code devise dans le texte
            m = re.search(r"\b(EUR|USD|GBP|CHF)\b", ext.extraction_text)
            devise = m.group(1) if m else ""
        predicted_output["seuil_defaut_croise"]["montant"] = montant
        predicted_output["seuil_defaut_croise"]["devise"] = devise

# Affichage du JSON reconstruit
print("\n📄  JSON reconstruit :")
print(json.dumps(predicted_output, ensure_ascii=False, indent=2))

# ---------------------------------------------------------------------------
# Benchmark — comparaison avec les sorties attendues
# ---------------------------------------------------------------------------
print("\n" + "-" * 72)
print("  BENCHMARK — Comparaison prédiction vs. vérité terrain")
print("-" * 72)

final_score, details = compare_json(predicted_output, expected_output)

print(f"\n{'Champ':<55} {'Attendu':<25} {'Prédit':<25} {'Score':>6}")
print("─" * 115)

for key, val_truth, val_pred, match_score in details:
    truth_str = str(val_truth)[:22]
    pred_str = str(val_pred)[:22] if val_pred is not None else "⚠ MANQUANT"
    icon = "✅" if match_score == 1 else ("⚠️" if match_score > 0 else "❌")
    print(f"  {icon} {key:<52} {truth_str:<25} {pred_str:<25} {match_score:>5.2f}")

# Résumé
print("\n" + "=" * 72)
fields_ok = sum(1 for _, _, _, s in details if s == 1)
fields_partial = sum(1 for _, _, _, s in details if 0 < s < 1)
fields_fail = sum(1 for _, _, _, s in details if s == 0)

print(f"  📊  SCORE FINAL : {final_score:.1f} / 100")
print(f"      Champs corrects  : {fields_ok}/{len(details)}")
print(f"      Champs partiels  : {fields_partial}/{len(details)}")
print(f"      Champs manqués   : {fields_fail}/{len(details)}")
print(f"      Temps d'extraction : {elapsed:.2f}s")
print("=" * 72)

# ---------------------------------------------------------------------------
# Sauvegarde du rapport
# ---------------------------------------------------------------------------
report = {
    "langextract_version": "1.1.1",
    "model_id": MODEL_ID,
    "extraction_time_seconds": round(elapsed, 2),
    "score": round(final_score, 2),
    "fields_total": len(details),
    "fields_ok": fields_ok,
    "fields_partial": fields_partial,
    "fields_fail": fields_fail,
    "predicted_output": predicted_output,
    "expected_output": expected_output,
    "details": [
        {"field": k, "expected": v_t, "predicted": v_p, "score": s}
        for k, v_t, v_p, s in details
    ],
}

report_path = os.path.join(DATA_DIR, "benchmark_report.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2, default=str)

print(f"\n📁  Rapport sauvegardé : {report_path}")

if final_score >= 90:
    print("🎉  Test RÉUSSI (score ≥ 90)")
    sys.exit(0)
elif final_score >= 70:
    print("⚠️   Test PASSABLE (70 ≤ score < 90)")
    sys.exit(0)
else:
    print("❌  Test ÉCHOUÉ (score < 70)")
    sys.exit(1)















# -------------------- version 2 --------------------------------------
# #!/usr/bin/env python3
# """Benchmark LangExtract v1.1.1 — Extraction de contrat de crédit."""

# import json, os, sys, time, re
# import langextract as lx
# from langextract.core import exceptions as lx_exceptions
# from utils import compare_json

# # --- Config ---
# DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
# API_KEY = "AIzaSyBUFHRDjCM_7ofMkZvYc8nzBT55987fsCE"
# MODEL_ID = os.environ.get("LANGEXTRACT_MODEL", "gemini-2.0-flash")

# if not API_KEY:
#     sys.exit("❌ LANGEXTRACT_API_KEY ou GEMINI_API_KEY non définie.")

# # --- Chargement ---
# with open(os.path.join(DATA_DIR, "test_datas.txt"), encoding="utf-8") as f:
#     raw_text = f.read()
# with open(os.path.join(DATA_DIR, "correct_outputs.json"), encoding="utf-8") as f:
#     expected = json.load(f)

# # --- Prompt : on demande un JSON complet directement ---
# PROMPT = """Extrais du contrat de crédit un JSON avec exactement cette structure :
# {"nom_projet","emprunteur","agent","facilites":[{"nom","montant"(int),"devise","type","maturite_mois"(int)}],
# "marge_initiale_pct"(float),"covenants":{"levier_max_2026","levier_max_2027",
# "couverture_interets_min","plafond_retraitements_ebitda_pct"},"seuil_defaut_croise":{"montant"(int),"devise"}}
# Retourne UNIQUEMENT le JSON brut, sans commentaire ni markdown."""

# EXAMPLE_TEXT = ('CONTRAT — PROJET "ALPHA"\nEmprunteur : ACME Corp. Agent : BNP S.A.\n'
#     'Tranche A : 100M EUR, Prêt à Terme, 60 mois. Marge : 2.50%.\n'
#     'Levier max 2026: 5.0:1, 2027: 4.5:1. Couverture min: 3.0:1. Plafond EBITDA: 10%.\n'
#     'Seuil défaut croisé : 5M EUR.')
# EXAMPLE_JSON = json.dumps({"nom_projet":"ALPHA","emprunteur":"ACME Corp.","agent":"BNP S.A.",
#     "facilites":[{"nom":"Tranche A","montant":100000000,"devise":"EUR","type":"Prêt à Terme","maturite_mois":60}],
#     "marge_initiale_pct":2.5,"covenants":{"levier_max_2026":5.0,"levier_max_2027":4.5,
#     "couverture_interets_min":3.0,"plafond_retraitements_ebitda_pct":10.0},
#     "seuil_defaut_croise":{"montant":5000000,"devise":"EUR"}}, ensure_ascii=False)

# examples = [lx.data.ExampleData(text=EXAMPLE_TEXT, extractions=[
#     lx.data.Extraction(extraction_class="contrat", extraction_text=EXAMPLE_TEXT, attributes={"json": EXAMPLE_JSON})
# ])]

# # --- Extraction avec retry ---
# print(f"{'='*60}\n  LangExtract v1.1.1 — Benchmark ({MODEL_ID})\n{'='*60}")
# result, elapsed = None, 0.0
# for attempt in range(1, 4):
#     print(f"\n⏳ Tentative {attempt}/3 …")
#     t0 = time.time()
#     try:
#         result = lx.extract(text_or_documents=raw_text, prompt_description=PROMPT,
#             examples=examples, model_id=MODEL_ID, api_key=API_KEY, extraction_passes=1)
#         elapsed = time.time() - t0
#         print(f"✅ Extraction en {elapsed:.2f}s")
#         break
#     except lx_exceptions.InferenceRuntimeError as e:
#         if "429" in str(e) and attempt < 3:
#             print(f"⚠️  Rate-limit. Attente 60s …"); time.sleep(60)
#         else:
#             sys.exit(f"❌ Erreur : {e}")

# if not result:
#     sys.exit("❌ Aucun résultat.")

# # --- Parsing du JSON depuis les extractions ---
# predicted = None
# for ext in result.extractions:
#     # Chercher le JSON dans les attributs d'abord, puis dans le texte
#     raw = ext.attributes.get("json", ext.extraction_text).strip()
#     raw = re.sub(r"^```\w*\n?|```$", "", raw).strip()  # nettoyage markdown
#     try:
#         predicted = json.loads(raw)
#         break
#     except json.JSONDecodeError:
#         continue

# if not predicted:
#     print("📋 Extractions reçues :")
#     for i, e in enumerate(result.extractions):
#         print(f"  [{i}] {e.extraction_class}: {e.extraction_text[:120]}")
#         if e.attributes: print(f"      attrs={e.attributes}")
#     sys.exit("❌ JSON non parsable.")

# # --- Benchmark ---
# print(f"\n📄 JSON extrait :\n{json.dumps(predicted, ensure_ascii=False, indent=2)}")
# score, details = compare_json(predicted, expected)

# print(f"\n{'-'*60}\n{'Champ':<50} {'Attendu':<20} {'Prédit':<20} {'Score':>5}\n{'─'*95}")
# for key, vt, vp, s in details:
#     icon = "✅" if s == 1 else ("⚠️" if s > 0 else "❌")
#     print(f" {icon} {key:<48} {str(vt)[:18]:<20} {str(vp)[:18]:<20} {s:>5.2f}")

# ok = sum(1 for *_, s in details if s == 1)
# print(f"\n{'='*60}\n  📊 SCORE : {score:.1f}/100  ({ok}/{len(details)} champs corrects, {elapsed:.2f}s)\n{'='*60}")

# # --- Rapport ---
# report = {"version": "1.1.1", "model": MODEL_ID, "time_s": round(elapsed,2),
#     "score": round(score,2), "predicted": predicted, "expected": expected}
# rpath = os.path.join(DATA_DIR, "benchmark_report.json")
# with open(rpath, "w", encoding="utf-8") as f:
#     json.dump(report, f, ensure_ascii=False, indent=2, default=str)
# print(f"📁 Rapport : {rpath}")
# sys.exit(0 if score >= 70 else 1)