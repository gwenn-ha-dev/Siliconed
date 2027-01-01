[English](CORE-AI.md) · Français

# Pourquoi nous parions sur Core AI

Siliconed avait ses propres noyaux de calcul pour le GPU. De bons noyaux. Le 21 novembre 2026, avec la 0.30, nous les avons tous jetés pour passer le moteur entier sur **Core AI**, le runtime qu'Apple livre avec macOS 27. Le jour de la bascule, nos rendus en int8 sont devenus *plus lents*. Nous avons publié quand même.

Cette page dit pourquoi, ce qu'il a fallu pour regagner ce temps, et ce que le pari coûte encore. Elle parle de choix ; pour savoir comment le moteur marche à l'intérieur, voyez [Le moteur](ENGINE.fr.md).

**En bref.**

- Un noyau n'est bon que sur la puce pour laquelle on l'a réglé. Il y a beaucoup de puces, et Apple règle les siens pour toutes.
- Nous décrivons donc *ce qu'il faut* calculer, et Core AI trouve *comment*, sur chaque Mac.
- Nous gardons ce que Core AI ne peut pas savoir : les modèles, la mémoire, qui travaille quand, et la preuve que l'image est juste.
- Le pari a payé : en int8, les cinq modèles que nous pouvons comparer se rendent en 16 à 30 % de temps en moins qu'avec nos propres noyaux, sur le même Mac.

**Sur cette page** : [Core AI](#core-ai-en-une-minute) · [la bascule](#la-bascule-chiffres-en-main) · [le pari](#pourquoi-le-pari-semble-bon) · [notre façon de faire](#notre-façon-de-nous-en-servir) · [le prix](#ce-que-ça-coûte) · [conseils](#si-vous-construisez-sur-core-ai) · [essayer](#le-voir-sur-votre-mac)

## Core AI en une minute

Core AI est le framework d'Apple pour [faire tourner des modèles d'IA sur Apple silicon](https://developer.apple.com/documentation/coreai), sur le CPU, le GPU et le Neural Engine. Il est arrivé avec macOS 27, et Apple dit que c'est [lui qui porte Apple Intelligence sur l'appareil](https://developer.apple.com/videos/play/wwdc2026/324/).

On lui donne une **fonction** : un graphe d'opérations, avec des entrées et des sorties. Core AI la **spécialise** pour le Mac où il se trouve, c'est-à-dire qu'il la compile pour cette puce et ce macOS, et il garde le résultat. Ensuite on l'appelle, autant de fois qu'on veut.

La route goudronnée passe par Python : on prend un modèle PyTorch, on le convertit avec les outils d'Apple, on livre le fichier obtenu, poids compris, dans son app. C'est une bonne route, et les [Core AI models](https://github.com/apple/coreai-models) d'Apple sont le bon point de départ. Nous l'avons quittée assez tôt, pour des raisons qui viennent [plus bas](#notre-façon-de-nous-en-servir).

## La bascule, chiffres en main

Jusqu'à la 0.21, Siliconed portait ses propres noyaux pour le GPU, pilotait lui-même le Neural Engine et l'unité matricielle du CPU, et passait environ une minute à mesurer chaque Mac avant son premier rendu, pour savoir quoi employer et où. C'était rapide. C'était aussi un second projet dans le premier, et chaque puce neuve pouvait le rouvrir.

Voici ce que la bascule a fait à une image de 1024² en int8, sur un seul et même Mac mini M5 Pro de 64 Go, en 8 pas, graine 42, le modèle chargé :

<p align="center"><img src="images/core-ai-switch.svg" width="900" alt="Des barres pour cinq modèles, en int8, en secondes, en 0.21 sur nos noyaux, en 0.30 la première sur Core AI, et en 0.40 : Krea 2 Turbo 32,0, 46,9, 26,4 ; Qwen-Image-2.1 21,3, 32,2, 17,9 ; Z-Image Turbo 18,8, 23,8, 15,7 ; MOSS-Image en 8 pas 22,3, 24,7, 15,5 ; Anima Turbo 8,9, 10,2, 7,1."></p>

| int8 | 0.21, nos noyaux | 0.30, la première sur Core AI | 0.40 |
|---|---:|---:|---:|
| Z-Image Turbo | 18,8 s | 23,8 s | **15,7 s** |
| Anima Turbo | 8,9 s | 10,2 s | **7,1 s** |
| Krea 2 Turbo | 32,0 s | 46,9 s | **26,4 s** |
| MOSS-Image, en 8 pas | 22,3 s | 24,7 s | **15,5 s** |
| Qwen-Image-2.1 Turbo | 21,3 s | 32,2 s | **17,9 s** |

Et dans le bf16 des éditeurs :

| bf16 | 0.21, nos noyaux | 0.30, la première sur Core AI | 0.40 |
|---|---:|---:|---:|
| Z-Image Turbo | 24,8 s | 23,8 s | **22,0 s** |
| Anima Turbo | 10,9 s | 7,9 s | **7,4 s** |
| Krea 2 Turbo | 45,4 s | 43,2 s | **42,6 s** |
| MOSS-Image, en 8 pas | 27,9 s | 25,7 s | **21,6 s** |
| Qwen-Image-2.1 Turbo | 29,2 s | 29,7 s | **29,0 s** |

Il y a deux choses à y lire.

**En bf16, les noyaux d'Apple ont égalé ou battu les nôtres dès le premier jour**, à une demi-seconde près sur Qwen-Image. Pour des noyaux que nous n'avions plus à écrire, c'est un très bon premier jour.

**En int8, nous avons perdu, jusqu'à moitié plus de temps, et c'était notre faute plus que celle de Core AI.** Nous lui donnions des poids int8 et des activations en flottants. Quand le moteur a su décrire le produit en int8 × int8, la forme que ce GPU est fait pour calculer vite, l'écart s'est refermé, puis inversé. La vitesse était à portée de main ; nous ne l'avions pas demandée comme il faut.

> **Les petites lignes.** Ce sont les chiffres publiés avec chaque version, pas une expérience de laboratoire : de l'une à l'autre, le moteur, ses fichiers et son protocole ont changé aussi. La 0.21 donne la médiane de trois rendus, la 0.40 le plus lent de deux. Le gain n'est donc pas celui de Core AI seul. Ce que le tableau montre, c'est que renoncer à nos noyaux ne nous a pas coûté notre vitesse.

Sur un M1 Pro de 16 Go, en int8, la 0.40 met 36,1 s sur Anima, 71,4 sur MOSS-Image en 8 pas, 73,4 sur Z-Image, 83,5 sur Qwen-Image-2.1 et 115,9 sur Krea 2. [Tous les chiffres](ENGINE.fr.md#les-chiffres).

## Pourquoi le pari semble bon

### Une description, toutes les puces

Un M1 Pro et un M5 Pro sont tous deux de l'« Apple silicon », et ils n'aiment pas du tout la même arithmétique. Le GPU du M1 Pro calcule en f16 près de deux fois plus vite qu'en bf16. Celui du M5 Pro n'est jamais aussi à l'aise qu'en multipliant de l'int8 par de l'int8.

Avec nos noyaux, cela faisait deux jeux de code, et un troisième en attente pour la puce suivante. Sur Core AI, le moteur décrit un calcul ; Core AI construit ce qui convient à la puce qu'il trouve. Il n'y a **aucun nom de puce dans notre moteur**, aucune table qui dise « sur un M3, fais ceci ». Un Mac qui n'existe pas encore fera tourner le même code.

Ce qui reste à trancher, nous le chronométrons. Là où deux façons de décrire un bloc sont justes toutes les deux, le moteur les essaie une fois sur votre Mac et garde la plus rapide ([comment](ENGINE.fr.md#ce-qui-calcule-chaque-format)).

### De bons algorithmes, écrits par ceux qui font la puce

Un produit de matrices, c'est trois boucles l'une dans l'autre. Un produit *rapide* dépend de la façon dont la puce déplace la mémoire, de combien de nombres elle prend à la fois, et de ce qu'elle sait faire pendant qu'elle attend. L'attention, c'est pire. Il y a là des années de travail, par des gens qui peuvent traverser le couloir pour demander comment le matériel se comporte.

Core AI a [des opérations faites pour les motifs courants](https://developer.apple.com/core-ai/), dont l'attention et la normalisation. Le moteur dit donc « attention », et pas « un produit, une division, un softmax, un autre produit ». Plus on laisse de sens dans la description, plus le compilateur a de place pour être malin. Nous écrivons moins, et ça tourne mieux : à ce prix-là, nous signons tous les jours.

Nous pourrions encore brancher un noyau à nous dans Core AI, qui le permet. Pour l'instant, il n'y en a aucun : cherchez un shader Metal dans `Engine/` et `App/`, vous reviendrez bredouille.

### Le Neural Engine, enfin

Chaque Mac Apple silicon en a un, et il est facile de le laisser dormir tout un rendu. Core AI l'ouvre depuis le même Swift que le GPU, sur la même mémoire.

Nous les faisons donc travailler tous les deux **sur le même bloc, en même temps** : le Neural Engine prend des rangées, le GPU prend les autres, et le partage bouge d'un pas à l'autre jusqu'à ce qu'ils finissent ensemble ([comment](ENGINE.fr.md#le-gpu-et-le-neural-engine)). Quand le GPU va plus vite seul, le Neural Engine retourne se coucher. Nous ne sommes pas là pour allumer une puce le temps d'une capture d'écran.

### Des progrès que nous n'écrivons pas

Quand Apple améliore un noyau, il arrive avec macOS, et tous les modèles en profitent. C'est du moins la promesse, et la part du pari que nous ne pouvons pas encore prouver : macOS 27 est jeune. Ce que nous pouvons faire, c'est nous en apercevoir. Une mise à jour de macOS fait mesurer votre Mac à neuf par le moteur : une voie plus rapide serait donc prise sans nouvelle version de Siliconed.

## Notre façon de nous en servir

<p align="center"><img src="images/engine-coreai.svg" width="900" alt="Qui fait quoi. Siliconed tient les modèles comme des données, écrit les fonctions, compte la mémoire, partage le travail et contrôle le résultat. Core AI compile chaque fonction pour ce Mac, choisit les noyaux, fusionne les opérations et les exécute. Le GPU et le Neural Engine calculent, sur la même mémoire. Les poids vont du fichier publié à cette mémoire sans entrer dans les fonctions."></p>

Core AI exécute très bien des fonctions. Ce qu'il ne fait pas, c'est faire tenir un modèle d'images plus gros que la mémoire de votre Mac pendant que vous naviguez sur le web. Cette part-là est à nous, et elle repose sur quatre choix.

### Les poids restent hors de la fonction

Par la route habituelle, un modèle est un seul fichier : le graphe et ses poids ensemble. Nous les séparons. **Nos fonctions ne contiennent aucun poids** ; elles les reçoivent en arguments, comme l'image elle-même.

Ça ressemble à un détail. Presque tout le reste en découle :

- **Une fonction sert tout le réseau.** Un transformeur, c'est des dizaines de blocs de même forme aux nombres différents. Nous compilons la forme une fois et changeons les nombres à chaque appel.
- **Un modèle peut dépasser la mémoire.** Les poids arrivent du disque, servent, et laissent la place aux suivants. La fonction ne s'en aperçoit pas ([l'anneau](ENGINE.fr.md#lanneau)).
- **Vos fichiers marchent tels quels.** Un fine-tune de Civitai, c'est d'autres nombres dans la même forme : rien à convertir, et rien à recompiler tant que son format se calcule de la même façon.
- **Une LoRA est un argument de plus**, calculée à côté des poids et jamais fondue dedans.

### De petites fonctions, et une boucle à nous

Nous pourrions confier tout le modèle en un seul grand graphe. Nous confions un bloc, ou une bande de l'image, et nous écrivons la boucle autour en Swift. Entre deux appels, le moteur reprend la main : il peut faire entrer des poids, déplacer des rangées d'une unité à l'autre, vous montrer un aperçu, ou s'arrêter parce que vous avez cliqué sur Arrêter.

Core AI est excellent *à l'intérieur* d'un appel. C'est entre les appels qu'un programme qui connaît tout le rendu peut encore aider.

### Écrites en Swift, sur votre Mac

Le moteur écrit ses fonctions lui-même, pour la taille exacte que vous demandez, sur le Mac qui va les exécuter. Pas de Python, pas de conversion, pas de téléchargement par taille.

Un modèle entre comme une donnée : un graphe tracé depuis le code même de son éditeur, et une courte description de la façon dont ses parties s'enchaînent. Le moteur en tire les fonctions. C'est ainsi qu'un seul moteur fait tourner douze modèles sans en connaître un seul par son nom ; il ne sait même pas ce qu'est une image, et [un test](../Engine/Tests/SiliCoreTests/EngineTests.swift) échoue s'il l'apprend.

C'est aussi là que nous nous éloignons le plus de la route goudronnée. Les outils d'Apple écrivent les fichiers de Core AI depuis Python ; nous écrivons le même genre de fichier depuis Swift. Pour être sûrs de bien parler la langue, [les tests](../Engine/Tests/SiliCoreTests/CoreAIAssetTests.swift) comparent ce que nous écrivons à ce qu'écrit le convertisseur d'Apple.

### Faire confiance, puis vérifier

Core AI choisit le chemin du calcul ; nous répondons de l'image. Chaque étage de chaque modèle se compare donc au code de son éditeur, canal par canal, contre des barres fixées d'avance. Vous pouvez [refaire les contrôles vous-même](VERIFY.fr.md).

C'est l'autre moitié du marché. Laisser quelqu'un d'autre écrire ses noyaux n'est confortable que si l'on s'aperçoit du jour où l'un d'eux se trompe.

## Ce que ça coûte

Aucun pari n'est gratuit. Voici l'addition.

- **macOS 27, ou rien.** Qui est sur macOS 26 reste sur Siliconed 0.21.
- **La première fois est plus longue.** Une fonction neuve doit être compilée, et cela se voit. L'app le fait d'avance, pendant que vous écrivez votre prompt, et une lumière le dit. Sur le M1 Pro de 16 Go, Z-Image prend 79,3 s la première fois, chargement compris, et 73,4 s ensuite.
- **Les bits ne sont pas à nous.** Une mise à jour de macOS peut arrondir autrement. La même graine donne la même image à l'œil, pas toujours le même fichier à l'octet près.
- **Nous ne pouvons pas ouvrir le capot.** Quand quelque chose est lent, nous ne pouvons pas lire le noyau. Nous le chronométrons, nous décrivons le calcul autrement, et nous le chronométrons encore.
- **Sa mémoire ne se calcule pas sur le papier.** Core AI a besoin de place pour travailler. Nous la lisons pendant qu'il tourne, et nous planifions le rendu suivant avec elle ([comment](ENGINE.fr.md#lue-pendant-quil-tourne)).
- **Le Neural Engine dit parfois non.** Certaines fonctions ne lui conviennent pas, sur certaines puces. Le GPU fait alors le travail seul, et le moteur le dit.
- **Nous dépendons d'Apple.** Si Core AI prend un mauvais virage, nous le prenons aussi. Ce risque nous semble plus petit que celui d'un développeur seul qui court après chaque puce d'Apple. Vous avez le droit de ne pas être d'accord ; les noyaux de la 0.21 sont toujours dans l'historique git.

## Si vous construisez sur Core AI

Ce que nous dirions à un ami, autour d'un café.

1. **Commencez par la route goudronnée.** Convertissez un modèle avec les outils d'Apple et voyez jusqu'où elle vous mène. Il n'en faut peut-être pas plus.
2. **Dites ce que vous voulez dire.** Donnez une attention comme une attention. Si un calcul est lent, soupçonnez votre description avant le noyau. Chez nous, c'était elle la coupable.
3. **Sortez les poids si vous répétez un bloc**, changez de modèle ou manquez de mémoire. Avec un seul petit modèle, laissez-les dedans : c'est plus simple.
4. **Faites de la compilation une part du dessin**, pas un accident du premier lancement. Décidez quand elle a lieu, et dites-le à l'utilisateur.
5. **Mesurez aussi sur un vieux Mac.** La forme la plus rapide sur un M5 n'est pas la plus rapide sur un M1, et la plupart des gens n'ont pas le M5.
6. **Ne supposez pas que le Neural Engine aide.** Chronométrez avec et sans. À côté du GPU, tous deux partagent la même mémoire, et l'un peut ralentir l'autre.
7. **Gardez une référence, et comparez.** Rapide et faux est très facile à atteindre.

Quatre leçons plus bas niveau, chacune avec son test, sont dans [Ce que Core AI nous a appris](ENGINE.fr.md#ce-que-core-ai-nous-a-appris).

## Le voir sur votre Mac

L'app ouverte et une image rendue :

```
silicontrol trace                     ce que chaque étage du dernier rendu a fait, et ce qu'il tenait
silicontrol ceilings                  chacune de ses opérations seule : le moins qu'elle puisse prendre sur ce Mac
silicontrol set neural-engine off     le GPU seul, pour comparer, jusqu'à ce que l'app quitte
```

Dans le code, dans l'ordre où nous le lirions, tout sous [`Engine/Sources/SiliCore`](../Engine/Sources/SiliCore) :

| | |
|---|---|
| `Program/Flow.swift` | un calcul écrit par son sens, sans nommer de format |
| `Program/Aicode.swift` | le même, changé en fonction Core AI |
| `Program/Functions.swift` | les fonctions écrites, compilées, gardées, chargées |
| `Block/` | le GPU et le Neural Engine sur un même bloc |
| `Stage/` | la mémoire : planifiée, puis tenue |

Le moteur est un paquet Swift à part, sous Apache 2.0, et il ne sait pas qu'il fait des images. Si vous l'essayez sur autre chose, [racontez-nous](https://github.com/gwenn-ha-dev/Siliconed/issues). Et si vous avez un Mac que nous n'avons jamais tenu, ceux de 8 Go avant tout, [vos temps](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml) éprouveraient ce pari mieux que tout ce que nous pouvons écrire ici.
