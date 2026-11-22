# Development Configuration

## Project Overview
Le projet aura pour but de développer une approche deep learning pour la génération de séquence protéique au sein d'une même famille protéique.
Le but sera donc d'explorer le monde des protéines au sein d'une même famille et d'extrapoler vers des séquences inconnues mais viables.

## Tech Stack
- Language: Python

## Code Style

### General
1) Très modulable, pas de "sur-patch";
2) Si on doit revenir en arrière pour patcher, pas de "if" à rallonge, on refactor les anciens morceaux pour fonctionner avec la suite;
3) On typera absolument tout;
4) On commentera de manière très frugale par exemple: {# Trie la liste, # Projection, " PL sur distance de propriété};
5) Les implémentations doivent être frugales, et modulable, pas de cas spécifique;
6) On fixera toujours la reproductibilité au maximum, et avec une seule SEED;
7) On ne s'étalera pas, et faire en une ligne ce qui est possible, utilisation de walrus, compréhension, etc ... le plus possible;
8) On écrira tous les tests dans utests/{section}/test.py, et je désignerai explicitement quelle test doit être fait et sur quelle fonction ainsi que la sortie attendue, ici what-oriented;
9) On fera la docstring très frugale aussi, avec des exemples d'utilisation en fin de docstring et why-oriented plutôt que what-oriented;
10) On aura aussi une batterie d'assert à respecter, qu'on mettra ensemble et avec un commentaire bref sur le what et why;
11) Dans les .ipynb, on n'écrira pas ou pas de code, seulement le minimum nécessaire, comme des variables globales pour définir le notebook etc ... Le code sera écrit dans des scripts qu'on appelera dans le notebook;
12) Tout le côté maths doit être explicité et référencé par exemple: {# Wald test [methodo/test/*.pdf];  # Wald IC [methodo/IC/*.pdf]} et tu construiras le rapport methodo/rapport.pdf expliquant pas à pas notre pipeline à mesure en LateX que tu compileras à chaque fois.


- Virtual Environment: /home/user/python/dataScience
Tu pourras installer les dépendances dont tu auras besoin.

### Naming
- Variables/functions: camelCase
- Components/Classes: PascalCase
- Constants: SCREAMING_SNAKE_CASE