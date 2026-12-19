"""Classificateur de tickets de support TI.

Lit tickets.csv, entraîne un modèle, mesure sa précision,
puis permet de tester des messages au clavier.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import accuracy_score, classification_report

# 1. Charger les données : une colonne "texte" et une colonne "categorie"
donnees = pd.read_csv("tickets.csv", encoding="utf-8")
print(f"{len(donnees)} tickets chargés")
print(donnees["categorie"].value_counts(), "\n")

# 2. Séparer : 80 % pour apprendre, 20 % pour tester le modèle sur des tickets jamais vus
textes_apprentissage, textes_test, cat_apprentissage, cat_test = train_test_split(
    donnees["texte"],
    donnees["categorie"],
    test_size=0.2,
    random_state=42,            # même découpage à chaque exécution
    stratify=donnees["categorie"],  # garde les mêmes proportions de catégories
)

# 3. Construire le modèle en deux étapes enchaînées
#    - TfidfVectorizer : transforme les phrases en nombres (poids des mots importants)
#    - LogisticRegression : apprend quels mots mènent à quelle catégorie
modele = make_pipeline(
    make_union(
        TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode", sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), strip_accents="unicode", sublinear_tf=True),
    ),
    LogisticRegression(max_iter=2000, C=10),
)

# 4. Entraîner le modèle sur les tickets d'apprentissage
modele.fit(textes_apprentissage, cat_apprentissage)

# 5. Évaluer sur les tickets de test
predictions = modele.predict(textes_test)
print(f"Précision globale : {accuracy_score(cat_test, predictions):.0%}\n")
print(classification_report(cat_test, predictions, zero_division=0))
print("Confusions (lignes = réel, colonnes = prédit) :")
print(pd.crosstab(cat_test, predictions, rownames=["Réel"], colnames=["Prédit"]), "\n")

print("Tickets mal classés :")
for texte, reel, prevu in zip(textes_test, cat_test, predictions):
    if reel != prevu:
        print(f"- {texte} | réel : {reel} | prévu : {prevu}")
print()

# 6. Petite démo : taper un message, le modèle propose une catégorie
print("Test en direct (laisser vide et appuyer sur Entrée pour quitter)")
while True:
    message = input("\nMessage du ticket : ").strip()
    if not message:
        break
    categorie = modele.predict([message])[0]
    probabilites = modele.predict_proba([message])[0]
    confiance = probabilites.max()
    print(f"Catégorie proposée : {categorie} (confiance : {confiance:.0%})")
