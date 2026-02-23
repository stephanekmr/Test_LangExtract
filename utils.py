from difflib import SequenceMatcher

def normalize_string(s):
    # On nettoie les chaînes pour la comparaison
    if s is None: return ""
    if isinstance(s, (int, float)):
        return str(s)
    return str(s).lower().strip()

def calculate_similarity(a, b):
    # On calcule un score de similarité entre 0 et 1
    return SequenceMatcher(None, normalize_string(a), normalize_string(b)).ratio()

def compare_json(prediction, truth):
    # Compare deux JSONs complexes et retourne un score /100.
    score = 0
    total_fields = 0
    details = []

    def flatten(d, parent_key=''):
        items = []
        if isinstance(d, dict):
            for k, v in d.items():
                new_key = f"{parent_key}.{k}" if parent_key else k
                if isinstance(v, dict):
                    items.extend(flatten(v, new_key).items())
                elif isinstance(v, list):
                    # Pour les listes, on trie pour comparer
                    items.append((new_key, sorted([str(i) for i in v])))
                else:
                    items.append((new_key, v))
        return dict(items)

    flat_pred = flatten(prediction)
    flat_truth = flatten(truth)

    # On boucle sur la vérité terrain
    for key, val_truth in flat_truth.items():
        total_fields += 1
        val_pred = flat_pred.get(key)
        
        match_score = 0
        if val_pred is None:
            match_score = 0
        elif isinstance(val_truth, (int, float)) and isinstance(val_pred, (int, float)):
            # Seuil de tolérance financière de 1%
            if val_truth == 0:
                match_score = 1 if val_pred == 0 else 0
            elif abs(val_truth - val_pred) <= abs(0.01 * val_truth):
                match_score = 1
            else:
                match_score = 0
        elif isinstance(val_truth, list):
            # Comparaison de listes
            match_score = 1 if val_truth == val_pred else 0
        else:
            # Similarité textuelle pour les noms d'entités, etc.
            match_score = calculate_similarity(val_truth, val_pred)
            if match_score > 0.85: match_score = 1 # Tolérance pour typos mineures
        
        score += match_score
        details.append((key, val_truth, val_pred, match_score))

    final_score = (score / total_fields) * 100 if total_fields > 0 else 0
    return final_score, details