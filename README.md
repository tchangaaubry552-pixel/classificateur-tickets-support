# Classificateur de tickets de support TI

Petit modèle de classification de texte en Python qui range une demande d'utilisateur dans une catégorie de support (réseau, accès et comptes, matériel, logiciel, messagerie).

Le projet s'appuie sur mon expérience en support informatique et en administration de systèmes (Dekoders Informatique & Services, ARGOS). Il me sert à pratiquer le cycle complet d'un projet d'apprentissage automatique : données, modèle, évaluation, analyse des erreurs, amélioration.

## Catégories

| Catégorie | Exemples |
|---|---|
| `reseau` | internet, wifi, VPN, DNS, pare-feu, serveurs |
| `acces_compte` | mot de passe, compte verrouillé, droits d'accès |
| `materiel` | écran, clavier, imprimante, pannes physiques, demandes d'équipement |
| `logiciel` | plantages, mises à jour, installations, virus, lenteurs |
| `messagerie` | Outlook, courriels, calendrier, spam |

## Données

`tickets.csv` contient environ 150 tickets en français (colonnes `texte` et `categorie`). Les tickets sont **écrits à la main** et ne proviennent pas d'un vrai système de tickets : c'est un jeu d'exemples synthétique, enrichi avec des formulations inspirées de situations rencontrées sur le terrain (vocabulaire courant, fautes de frappe, phrases courtes).

### Règles de classement des cas ambigus

- Tout ce qui bloque un flux réseau (pare-feu, DNS, VPN) est classé `reseau`.
- Une lenteur générale sans autre symptôme est classée `logiciel`.
- Une demande d'équipement (écran, souris, chargeur) est classée `materiel`.
- Un problème d'accès à la messagerie est classé `messagerie`, sauf si c'est le mot de passe de session qui est en cause (`acces_compte`).

## Méthode

1. Les mots et les suites de lettres de chaque ticket sont transformés en nombres avec TF-IDF.
2. Une régression logistique apprend à associer ces nombres à une catégorie.
3. Le jeu est séparé en 80 % pour l'apprentissage et 20 % pour le test, avec les mêmes proportions de catégories.
4. Si la confiance du modèle est inférieure à 60 %, le ticket est signalé comme incertain, pour qu'un technicien le vérifie.

## Résultats

| Version du modèle | Précision |
|---|---|
| TF-IDF sur les mots uniquement | 61 % |
| Mots et suites de lettres, sans accents | 74 à 75 % |

Le jeu de test ne contient qu'environ 30 tickets : un seul ticket mal classé change la précision de 3 points. Ces chiffres sont donc indicatifs. Une validation croisée à 5 découpages donne environ 69 % pour la deuxième version, avec une marge d'erreur d'environ 8 points.

### Analyse des erreurs

Les erreurs viennent de trois causes :

- **Associations de mots trompeuses** : un mot comme « adresse » ou « redémarre » existe dans plusieurs catégories et le modèle suit le mot plutôt que le sujet.
- **Tickets réellement ambigus** : « le pare-feu bloque l'application », « mon ordinateur est lent ». Même un technicien hésiterait. D'où les règles de classement ci-dessus.
- **Vocabulaire absent** : par exemple « mails » alors que les premiers tickets disaient « courriels ». L'ajout de formulations réelles a corrigé cette erreur.

## Installation et utilisation (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train.py
```

Le script affiche la précision, la matrice de confusion et les tickets mal classés, puis propose de tester ses propres messages.

## Limites

- Jeu de données petit et non issu d'un système réel.
- Cinq catégories seulement, avec des cas frontières.
- Aucune évaluation sur des tickets d'une autre organisation.

## Pistes d'amélioration

- Agrandir le jeu de données avec de vrais tickets anonymisés.
- Comparer avec d'autres modèles (SVM, Naive Bayes) et avec des représentations de phrases (embeddings).
- Permettre plusieurs catégories par ticket.
- Mettre le modèle à disposition dans une petite interface web.

## Outils

Python, pandas, scikit-learn.
