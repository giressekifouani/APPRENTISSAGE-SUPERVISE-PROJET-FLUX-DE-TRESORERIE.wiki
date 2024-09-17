# Introduction
Avec la croissance et l’abondance de données, le traitement, l’analyse et l’interprétation de celles-ci deviennent des problématiques majeures. Grâce à l’intelligence artificielle, il est désormais possible d’interpréter ces données avec précision. Ce projet vise à collecter et analyser les flux de trésorerie d’une entreprise, afin de prédire les pénuries de liquidités et de gérer les délais de paiement grâce aux flux d’entrée et de sortie.

J'ai conçu une application web pour la collecte de ces données de trésorerie et développé une interface avec la bibliothèque Streamlit de Python pour la prédiction. J'ai également défini la problématique, collecté et prétraité les données, puis mis en place un modèle de régression linéaire pour prédire les pénuries de liquidités, avant d’évaluer la performance du modèle.

# Problématique
La problématique principale de ce projet est de donner une vision claire et globale des transactions de trésorerie d’une entreprise. Une société financière souhaite connaître ses mouvements financiers et anticiper les pénuries de liquidités causées par les retards de paiement de ses clients. Sans outil prédictif, il est difficile de prévoir les moments de tension financière.

L’apprentissage automatique peut résoudre ce problème en analysant les données historiques des transactions et en fournissant des prévisions basées sur ces données.

Collecte et analyse des données
Les données sont collectées grâce à l'application web mise en place, qui enregistre les transactions de flux d'entrée et de sortie ainsi que les factures des clients.

Les principales données collectées incluent :

Historique des transactions : numéro de compte, date de transaction, montant, type de paiement, retard, etc.
Factures : numéro de facture, montant HT, montant TTC, solde dû, état de la facture (payée ou non), etc.
Entraînement et test des données collectées


L'entraînement du modèle est réalisé en utilisant une régression linéaire supervisée. La variable cible Y = Montant est prédite en fonction des variables explicatives X = {mois, montant_flux, retard}.

J'ai divisé les données en deux ensembles :

X_train : ensemble d'entraînement pour ajuster le modèle
Y_test : ensemble de test pour évaluer la performance du modèle
Création du modèle
La régression linéaire simple consiste à ajuster une droite qui minimise l'erreur entre les valeurs réelles et celles prédites. L'équation du modèle est la suivante :

y = β_0 + β_1 * x
où β_0 et β_1 représentent respectivement l'ordonnée à l'origine et la pente de la droite. Ces coefficients sont calculés via la méthode des moindres carrés.

### Calcul des Coefficients

β_1 = [n * Σ(X_i * Y_i) - ΣX_i * ΣY_i] / [n * Σ(X_i^2) - (ΣX_i)^2]

β_0 = Ȳ - β_1 * X̄
où n est le nombre d'observations, X_i et Y_i sont les données, et X̄ et Ȳ sont les moyennes des valeurs de X et Y.

# Prédiction du modèle
La prédiction permet de voir comment la variable cible Y évolue en fonction des variables explicatives X. Les résultats obtenus après l’entraînement du modèle sont comparés aux données réelles pour évaluer la précision des prévisions.

# Évaluation de la performance du modèle
L'évaluation se fait à l'aide de deux métriques : l'erreur quadratique moyenne (EQM) et le coefficient de détermination R².

EQM = (1 / n) Σ (Y_i - Ŷ_i)^2

R² = 1 - [Σ (Y_i - Ŷ_i)^2 / Σ (Y_i - Ȳ)^2]
### Remarques :

Si R² = 1, le modèle prédit parfaitement les données.
Si R² = 0, le modèle ne fait pas mieux que la moyenne des données.
Si R² < 0, le modèle prédit moins bien que la moyenne.
Si R² > 1, cela n'a pas de signification interprétable.
Application du modèle en Python
J'ai utilisé Python avec les bibliothèques Streamlit (pour créer une interface web interactive) et Scikit-learn (pour le machine learning). Voici les étapes pour mettre en œuvre le modèle :

### Installation des bibliothèques :


pip install streamlit sklearn pandas matplotlib numpy
### Préparation des données :

df = df[['mois_num', 'Montant', 'Paiement', 'Retard']]
Création des ensembles d'entraînement et de test :

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
Entraînement du modèle :

model = LinearRegression()
### Prédiction des valeurs :

Y_pred = model.predict(X_test)
### Calcul de l'erreur quadratique moyenne (EQM) :
mse = mean_squared_error(y_test, y_pred)
### Calcul du coefficient de détermination R² :

r2 = r2_score(Y_test, Y_pred)
### Comparaison des valeurs réelles et prédites :

result_df = pd.DataFrame({'Réel': y_test, 'Prédit': y_pred})

# Conclusion

La mise en place d’un modèle d’apprentissage supervisé pour la prédiction des flux de trésorerie permet de mieux anticiper les besoins en liquidités et de gérer efficacement les retards de paiement. Ce projet a montré la faisabilité d'une telle solution, mais des améliorations sont encore possibles, notamment par l'utilisation de modèles plus complexes comme les forêts aléatoires ou les réseaux de neurones.

Je reste ouvert à toutes suggestions et contributions à l'adresse [mpassi.mignon-giresse@ugb.edu.sn](mailto:mpassi.mignon-giresse@ugb.edu.sn), ainsi que sur mes réseaux sous le nom de Giresse M. KIFOUANI. Les codes sources et la base de données pour les tests sont disponibles sur mon GitHub à l'adresse suivante : [github.com/giressekifouani](https://github.com/giressekifouani).

## Références
1. Module 13 Régression, Louis Houde
Département de Mathématiques et d’informatique, Université du Québec à Trois-Rivières
2. Apprentissage supervisé, Aurelien Garivier