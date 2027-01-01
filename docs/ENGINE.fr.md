[English](ENGINE.md) · Français

# Le moteur de Siliconed

Siliconed fait tourner sur votre Mac des modèles d'image et de vidéo publiés, du prompt au fichier, sans rien envoyer nulle part. Cette page dit comment : ce qui calcule, comment un modèle plus gros que la mémoire se rend quand même, et comment chaque résultat se vérifie. Pour ce que fait l'app, voir [L'app Siliconed](APP.fr.md) ; pour savoir pourquoi il calcule sur Core AI, ce que cela a coûté et rapporté, [Pourquoi nous parions sur Core AI](CORE-AI.fr.md).

**L'idée en cinq lignes.**

- Un seul runtime, le Core AI d'Apple. Le moteur écrit lui-même les fonctions, opération par opération, et leur passe les poids.
- Les fichiers publiés sont lus tels quels. Rien n'est converti sur le disque.
- La mémoire se compte avant d'être prise. Ce qui ne tient pas est refusé tout de suite, ou ses poids se lisent sur le disque à tour de rôle pendant que le GPU calcule.
- Le GPU et le Neural Engine se partagent le travail d'un même bloc. Le partage se mesure sur votre Mac, pendant qu'il rend.
- Chaque étage est comparé à la référence de l'éditeur, et vous pouvez refaire la comparaison chez vous.

**Sur cette page** : [un rendu](#un-rendu-du-prompt-au-png) · [les modèles](#les-modèles) · [Core AI](#core-ai) · [les formats](#les-formats-des-poids) · [la mémoire](#la-mémoire-et-le-budget) · [le Neural Engine](#le-gpu-et-le-neural-engine) · [le décodeur](#le-décodeur-par-bandes) · [l'app et son worker](#lapp-et-son-worker) · [l'interface](#linterface) · [les chiffres](#les-chiffres) · [la vérification](#la-vérification) · [construire](#construire-depuis-les-sources)

Quelques mots reviennent partout. Un modèle, c'est trois réseaux : un **encodeur de texte**, qui lit le prompt ; un **DiT**, le transformeur qui change le bruit en image, pas après pas ; un **VAE**, qui change en pixels l'image compressée du DiT, le **latent**. Un **étage** est l'un d'eux au travail : sa mémoire, ses poids, ses fonctions. Les **rangées** sont les morceaux de l'image et du texte, une par jeton, que calcule un transformeur.

## Un rendu, du prompt au PNG

<p align="center"><img src="images/engine-render.svg" width="900" alt="Le trajet d'un rendu : contrôles, tokenizer, encodeur de texte ; puis le bruit de la graine, les pas du DiT et le décodeur du VAE, jusqu'au PNG. En dessous, les trois étages dans le temps : chacun peut s'ouvrir pendant les derniers appels du précédent, là où la limite de mémoire tient les deux."></p>

1. **Les contrôles.** Le modèle est installé, sa licence acceptée, la taille permise. Les côtés d'une image sont des multiples de 16 (32 pour Qwen-Image-2.1 et les deux MiniMax), à partir de 512 pixels ; certains modèles ont leurs propres bornes.
2. **Les jetons.** Le prompt devient une suite d'identifiants. Leur nombre donne au DiT ses formes : le DiT et le décodeur sont donc jugés maintenant contre la limite de mémoire, et un rendu qui ne peut pas tenir est refusé avant toute minute de calcul. Aucun modèle ne coupe un prompt ; un prompt trop long est refusé.
3. **Le texte.** L'encodeur change les jetons en ce que lit le DiT. Une série sur un même prompt ne l'encode qu'une fois.
4. **Le bruit.** Celui de la graine est celui de `torch.randn` sur le CPU, au bit près.
5. **Les pas.** Le DiT est appelé à chaque pas ; l'échantillonneur (Euler, Euler a, DPM++ 2M, UniPC) déplace le latent sur le CPU entre deux appels. L'aperçu est une simple projection du latent : il ne coûte aucun décodage.
6. **Les pixels.** Le VAE décode le latent, et le PNG s'écrit en sRGB avec sa recette dedans : le prompt, la graine, les réglages, et pas de date.

Un étage est lâché dès qu'il a répondu. Là où la limite de mémoire en tient deux, le suivant s'ouvre pendant les derniers appels du précédent : ses poids sont lus et ses fonctions chargées pendant que le GPU travaille encore.

## Les modèles

| Modèle | Pas | Encodeur de texte | VAE | En propre |
|---|---:|---|---|---|
| Z-Image Turbo | 8 | Qwen3-4B | celui de Flux, 16 canaux | |
| Anima Turbo | 8 | Qwen3-0.6B, avec le tokenizer de T5 | celui de Qwen-Image | le plus léger |
| Krea 2 Turbo | 8 | Qwen3-VL-4B | celui de Qwen-Image | |
| MOSS-Image, MOSS-Image Base, Kromoss | 50 | Qwen3.5-9B | celui de FLUX.2 | guidés : deux évaluations par pas ; 8 pas sans guidage sous une LoRA DMD |
| Qwen-Image-2.1 Turbo | 8 | Qwen3-VL-8B | le sien, 64 canaux | édite d'après des images de référence ; son encodeur est aussi [le rédacteur](#le-rédacteur) |
| Ideogram 4.6 | 12 | Qwen3-VL-8B | celui de FLUX.2 | vous apportez le fichier du DiT, depuis votre compte Hugging Face |
| FLUX.2 klein 4B | 4 | Qwen3-4B | celui de FLUX.2 | |
| FLUX.2 klein 9B | 4 | Qwen3-8B | celui de FLUX.2 | |
| MiniMax-H3-Image | 6 | Qwen3-VL-32B | le sien, 96 canaux | en int8 seulement ; de 2048² à 4096² ; édite d'après des images de référence |
| MiniMax H3 | 49, ou 4 sous une LoRA turbo | Qwen3-VL-32B | les siens, vidéo et son | en int8 seulement ; vidéo et son en stéréo |
| Kandinsky ImageSR 2.0 | 1 | aucun | celui de Z-Image | agrandit une image |

Un modèle est surtout fait de données. Ses réseaux sont des graphes tirés du code même de l'éditeur, dans `App/Sources/SiliconedKit/Model/Graphs` ; son manifeste, dans `Model/Manifests`, dit comment ils s'enchaînent, quels fichiers ils lisent et comment ils se contrôlent. Le moteur tire ses fonctions de ces graphes.

### Éditer d'après des références

Qwen-Image-2.1 et MiniMax-H3-Image lisent deux fois les images de référence : la tour de vision de l'encodeur les voit avec le prompt, et l'encodeur du VAE en fait des latents que le DiT lit à côté de l'image qu'il compose. Dans Qwen-Image-2.1, la part des références ne dépend pas du pas : elle se calcule une fois par rendu, puis se relit.

### La vidéo et le son

MiniMax H3 fait 5, 10 ou 14 secondes à 24 images par seconde, avec une première et une dernière image si vous les donnez. Le DiT porte deux flux, celui de l'image et celui du son, sur une même horloge, chacun avec son calendrier.

Le son est décodé d'abord, en entier, et son décodeur lâché. L'image l'est ensuite, clip par clip, chacun fondu dans le suivant, et chaque image part à l'encodeur dès qu'elle est prête : le film n'est jamais entier en mémoire. Le fichier est un MP4 en HEVC ou en H.264 avec un son AAC, ou un `.mov` en ProRes 422 HQ avec un son non compressé.

### Agrandir avec Kandinsky

Kandinsky ImageSR 2.0 redessine une image en ×1, ×2 ou ×4, en un seul pas, sans prompt ni graine. L'image est coupée en tuiles de 1024 pixels qui se recouvrent d'un quart et se fondent l'une dans l'autre. Toutes les tuiles sont encodées, puis toutes restaurées, puis toutes décodées : un seul réseau en mémoire à la fois, chacun jugé contre la limite avant que le premier démarre.

### Le rédacteur

L'encodeur de texte de Qwen-Image-2.1 est un modèle de langue, qui sait aussi écrire. Installé seul, il suffit pour réécrire un prompt, décrire une image, ou préparer ce que demande l'assistant. Il tourne en deux programmes : l'un lit la demande, l'autre écrit un jeton à la fois sur les clés et les valeurs que garde le moteur. À chaque jeton il prend le plus probable, une pénalité posée sur ceux déjà écrits, sauf dans les plans de l'assistant : rien n'est tiré au hasard. Il écrit avant un rendu, jamais pendant qu'un rendu calcule, et ce qu'il garde entre deux demandes est la première mémoire lâchée.

### Les LoRA

Une LoRA se lit dans le fichier de son auteur et se calcule à côté du produit qu'elle change, dans la même fonction. Elle n'est jamais fondue dans les poids ; seule une différence de biais, quand elle en porte une, s'ajoute au biais.

## Core AI

**Un seul runtime : Core AI, celui d'Apple, arrivé avec macOS 27.** Le moteur est le module Swift `SiliCore`, dans `Engine/`. Il écrit des fonctions Core AI de formes fixes, une opération après l'autre (produits, attentions, normes, convolutions), et les appelle dans une boucle. Aucun noyau de calcul n'est de nous : [pourquoi](CORE-AI.fr.md).

**Une fonction ne contient aucun poids.** Les poids sont des arguments : des vues sur une mémoire que le moteur a remplie. Une même fonction sert donc tous les blocs d'un transformeur, et les poids peuvent aller et venir sans que rien se recompile.

**La frontière.** Le moteur connaît des tenseurs, des groupes de poids, des fonctions, des octets et des secondes. Il ne connaît aucun mot de l'image, et un test échoue s'il en apprend un. L'app déclare ses modèles dans les termes du moteur.

**La compilation.** Core AI compile une fonction pour ses formes, et la garde. L'app le fait faire d'avance, au fond : pour le modèle et la taille du formulaire, et pour chaque modèle installé, à la première de ses tailles, une fois installé ou importé et après une mise à jour de l'app ou de macOS. La lumière de Core AI le dit. Un rendu qui vient avant ses compilations, à une taille neuve ou avec une LoRA d'un rang neuf, fait d'abord ce qui reste, une fois.

**Les bits appartiennent au système.** Une mise à jour de macOS peut déplacer un arrondi. Une même graine donne la même image à l'œil, pas toujours le même fichier octet pour octet. Ce que tient Siliconed, c'est l'écart à la référence, étage par étage ([VERIFY.fr.md](VERIFY.fr.md)).

## Les formats des poids

Un encodeur de texte, un DiT et un VAE sont trois fichiers, chacun dans son format. Ce format se lit dans l'en-tête du fichier, jamais dans son nom. Plusieurs formats d'un même composant tiennent côte à côte ; vous choisissez celui qui rend, et tout mélange se rend.

<p align="center"><img src="images/engine-formats.svg" width="900" alt="Du fichier au calcul. Encodeur de texte et DiT : le bf16, le fp16 et le fp32 se calculent en flottants, les gros GGUF dépliés en bf16 ; l'int8 et les codes plus courts de ComfyUI en int8 ; les GGUF de 4 bits ou moins, le NVFP4 et le fp8 sont quantifiés en int8 à la lecture. VAE : bf16 ou f16 au GPU, f32 pour un fichier fp32."></p>

| Dans le fichier | Dans un encodeur de texte ou un DiT | Dans un VAE |
|---|---|---|
| bf16, fp16 | tels quels | tels quels |
| fp32 | arrondi à 16 bits | calculé en f32 |
| int8, une échelle par rangée | tel quel : int8 × int8 sur les codes de ConvRot ; ceux d'un encodeur de texte sans ConvRot (SDNQ) se multiplient en flottants | déplié ; refusé si ConvRot l'a tourné |
| int4 à une échelle par rangée | élargi en int8, exactement | déplié |
| codes de 3 à 6 bits de ComfyUI, à une échelle par groupe | arrondis en codes int8 | dépliés |
| fp8, une échelle par matrice | quantifié en int8 ; déplié en bf16 à côté de couches en flottants | déplié en bf16 |
| NVFP4 | quantifié en int8 | déplié |
| GGUF, de Q2 à Q8 | 4 bits ou moins pour l'essentiel : quantifié en int8 ; au-dessus : déplié en bf16 | déplié |

**Quantifié en int8** veut dire : chaque matrice prend une échelle par rangée, après la rotation dont se sert ConvRot, au moment où elle est lue. Cela se passe en mémoire, le fichier reste comme il est. C'est un arrondi de nous, en plus de celui du fichier, et l'app le dit. Là où une liste de couches garde des flottants entiers à côté de son fp8 ou de son NVFP4, toute la liste est dépliée en bf16 à la place.

**Ce qui est refusé** l'est par son nom, avant tout calcul : un DiT dont les codes int8 ne sont pas tournés par 256, un VAE dont les codes le sont, un fp8 à plusieurs échelles par matrice, une quantification que le moteur ne connaît pas.

**Nous proposons deux piles cohérentes** : les flottants de l'éditeur, et l'int8 (l'encodeur et le DiT, avec le VAE de l'éditeur ; le petit encodeur d'Anima reste en bf16). Elles seules sont jugées contre des références.

### Ce qui calcule chaque format

Le GPU calcule un bloc dans le format du fichier ou en f16, selon ce qui va le plus vite **sur ce Mac et pour ce bloc**. Les deux sont chronométrés une fois, avant le premier rendu, et la réponse se garde.

- **Dans le format du fichier** : les flottants bf16 ou fp16 tels quels, ou des poids int8 fois des activations int8, sommés sur 32 bits.
- **En f16 sous une garde** : le f16 ne va que jusqu'à 65 504, et certains modèles le dépassent. Le moteur met les rangées à l'échelle par des puissances de deux pour qu'elles restent dans la plage, ce qui ne coûte aucune précision.

Sur des flottants, le Neural Engine à côté, une égalité à 3 % près va au f16 : les deux unités parlent alors le même format. Le format d'un VAE se choisit de la même façon, sauf pour un fichier fp32, calculé en f32, et un fp16, calculé en f16.

Le Neural Engine ne calcule qu'en f16. Sur des fichiers int8, il lit des poids int8 et des activations f16.

## La mémoire et le budget

La mémoire d'un Mac est commune : le CPU, le GPU et le Neural Engine y lisent les mêmes octets, et vos autres apps aussi. Siliconed se donne une limite, le **budget** : par défaut ¾ de la mémoire du Mac moins 2 Go.

| Mac | 8 Go | 16 Go | 24 Go | 64 Go |
|---|---:|---:|---:|---:|
| Budget par défaut | 4 Go | 10 Go | 16 Go | 46 Go |

Il se règle dans l'app, de 4 Go à la mémoire du Mac moins 4 Go, sans jamais dépasser ce que Metal laisse tenir au GPU de ce Mac, parfois un peu moins. Il borne ce que macOS compte au processus du moteur. macOS laisse hors de ce compte la mémoire de travail du Neural Engine, que le budget ne couvre donc pas ; `silicontrol trace` la donne à part (`neural_engine_bytes`).

<p align="center"><img src="images/budget.svg" width="900" alt="Un étage sous la limite de mémoire : le plancher, l'arène avec les deux emplacements de son anneau nourris par les fichiers publiés, les poids gardés, la part de Core AI lue en vol et une marge ; en dessous, les rangées d'un bloc partagées entre le Neural Engine et le GPU, le GPU seul pour l'attention."></p>

### Comptée avant d'être prise

Le plan d'un étage est une somme, à l'octet : le **plancher**, ce que le processus tient déjà, plus l'**arène**, une seule mémoire pour les tenseurs de l'étage, ses poids fixes et les emplacements de l'anneau. Ce qu'aucun plan ne fait tenir est refusé tout de suite, avec le chiffre qui manque.

Un étage peut avoir plusieurs formes : des appels plus hauts, ou des bandes plus hautes, tiennent plus et vont plus vite. Le moteur prend la première qui tient.

### Lue pendant qu'il tourne

Deux choses ne se comptent pas sur le papier. **La part de Core AI**, la mémoire de travail de ses fonctions, se lit chaque milliseconde pendant que l'étage tourne, et sa plus haute valeur se garde sur le Mac pour la fois suivante. **Les poids gardés** se décident d'après elle : un groupe ne reste en mémoire que si l'empreinte à sa crête, le groupe et une marge (512 Mo, ou 5 % de la part de Core AI si c'est plus) tiennent ensemble sous le budget.

Une forme jamais lue sur ce Mac s'estime d'après ses parentes, les mêmes fonctions à une autre taille ou une autre hauteur. Sans parente, l'étage prend sa forme la plus sobre. Un décodeur, lui, est lu d'avance, au fond, avant que le premier rendu en ait besoin : au Mac mini M5 Pro sous une limite de 10 Go, le premier rendu de Z-Image en int8 à 1024² est passé de 24,2 à 21,0 s, celui d'Anima de 14,6 à 13,3.

### L'anneau

<p align="center"><img src="images/engine-ring.svg" width="900" alt="Huit groupes de poids, quatre gardés en mémoire et quatre lus à tour de rôle dans deux emplacements. Pendant que le GPU calcule un groupe, le lecteur remplit l'autre emplacement avec le suivant."></p>

Les poids qui ne peuvent pas rester passent par un **anneau** de deux emplacements. Le GPU calcule sur l'un pendant qu'un lecteur remplit l'autre depuis le fichier publié. Remplir un emplacement, c'est surtout convertir, sur tous les cœurs du CPU ; le disque est rarement ce qui prend le temps.

MiniMax-H3-Image en 2048² sous le budget d'un Mac de 24 Go en est l'exemple : 32 des 50 groupes de son DiT étaient gardés, les 18 autres relus à chaque pas (0.34).

Les poids gardés sont verrouillés en mémoire autant que macOS le permet. Sans cela, macOS les compresse entre deux pas et chaque appel paie pour les déplier : Z-Image en int8 à 1024² sur un M1 Pro de 16 Go, un navigateur ouvert, prenait 83 à 86 s sans verrou, 79 s avec.

### Le fusible

Une veille lit l'empreinte chaque milliseconde et arrête le processus du moteur s'il passe le budget. Un plan bien écrit ne la déclenche jamais : un rendu qu'elle arrête est une faute, dont nous cherchons la cause. La forme qui l'a fait sauter est marquée, et cette version du moteur ne la reprend plus sous le même budget.

### Ce que Core AI nous a appris

- Un tenseur qui ne commence pas sur une page de mémoire est copié à chaque appel. Chaque tenseur commence donc sur une page.
- Une fonction retient les tampons de son dernier appel jusqu'à ce qu'on la rappelle ou qu'on la lâche. Ce qu'écrit le dernier appel d'un étage est donc posé à part de son arène. Et un second appel en vol coûte un second jeu de mémoire de travail : un transformeur n'a qu'un appel en vol par fonction.
- Ce que laisse un étage fermé met une seconde ou deux à partir. Le suivant se planifie avec ce reste, et ne l'attend que si cela change sa forme.
- La file de Core AI ne supporte pas deux attentes en même temps. Ses appels passent donc par un fil à la fois.

Chacun de ces faits est un test qui tourne sur le GPU du Mac (`RunTests`).

## Le GPU et le Neural Engine

Le Neural Engine est une unité à part, douée pour les produits, sur la même mémoire. Dans un bloc de transformeur, certaines étapes calculent chaque rangée seule (normes, produits, activations) : elles se partagent par rangées. L'attention lit à travers toutes les rangées : elle reste au GPU.

<p align="center"><img src="images/engine-block.svg" width="900" alt="Un bloc dans le temps. Le GPU calcule l'attention pour les premières rangées, puis pour les autres ; le Neural Engine commence ses produits dès que les premières rangées sont prêtes, unité par unité ; les deux finissent ensemble, puis le bloc suivant commence. Le CPU récrit les poids du Neural Engine pendant qu'il se repose."></p>

**Le Neural Engine prend les premières rangées, le GPU le reste.** Pour le lancer tôt, le GPU calcule d'abord ce qu'il faut à la première unité du Neural Engine, puis tout le reste. Pour Qwen-Image-2.1 en int8 sur le M1 Pro de 16 Go à 1024², cela vaut 5,2 % d'un pas.

**Une unité** est ce que prend un appel du Neural Engine : 512 rangées sur des codes int8 ou là où un bloc en a moins de 2048 à partager, 1024 en f16. Mesuré sur le M1 Pro de 16 Go à 1024² : MOSS-Image en int8 prend 8,55 s le pas par 512, contre 9,15 par 1024 ; Anima en bf16, 3,60 s par 1024 contre 3,78 par 512.

**Ses poids sont une copie**, de quoi faire un bloc, dans la disposition qu'il lit. Le CPU la récrit pour le bloc suivant pendant que le Neural Engine se repose. Cette copie est comptée dans le plan.

**Deux formats peuvent se côtoyer.** Quand le GPU reste dans le format du fichier, chaque unité garde ses rangées dans le sien, au sein du même tenseur ; le GPU convertit celles du Neural Engine là où il lit à travers toutes.

### La part, pas après pas

<p align="center"><img src="images/engine-share.svg" width="900" alt="À gauche, un dessin : plus le Neural Engine prend de rangées, moins le GPU met de temps et plus le Neural Engine en met ; le meilleur partage est là où les deux finissent ensemble. À droite, un rendu dont le partage bouge aux pas 3 et 5, puis reste."></p>

Chaque pas est chronométré. Le moteur prédit le temps de chaque part possible, parmi celles qui tiennent sous le budget, et ne bouge que si le gain dépasse le bruit entre deux pas et paie le déplacement sur les pas qui restent.

**Se passer du Neural Engine est une part comme une autre.** Seul, le GPU peut calculer une rangée plus vite qu'à côté du Neural Engine : ce gain se garde aussi, et dit si la part nulle vaut un essai. À égalité, elle l'emporte. Une fois tenue, la meilleure autre part se réessaie 8 pas plus tard, puis après un délai doublé à chaque défaite : un Neural Engine ralenti par la chaleur ou par une autre app est repris dès qu'il va mieux.

Un bloc jamais vu part de là où les deux unités devraient finir ensemble, aux débits connus de ce Mac. Un bloc déjà vu part de ses derniers rendus. `silicontrol set neural-engine off` laisse tout au GPU, pour un diagnostic.

**Un Neural Engine peut refuser une fonction.** Son bloc se calcule alors au GPU seul, et le moteur le dit. Cas connu : celui du M1 Pro refuse le feed-forward de MiniMax-H3-Image, un modèle que ses 16 Go ne rendent de toute façon pas.

### Deux flux, un bloc

Certains transformeurs calculent les rangées de l'image et celles du texte par les mêmes opérations avec d'autres poids, et ne les réunissent que dans l'attention. Le moteur les récrit en un seul flux avec une frontière : les mêmes fonctions, liées à d'autres poids au-delà. Le Neural Engine prend sa part dans la première partie.

### Ce que retient un Mac

Tout ce qui est mesuré se garde pour ce modèle de Mac et ce build de macOS : les parts de Core AI, le partage de chaque bloc, le format le plus rapide au GPU, le débit de chaque unité. Tout, sauf les lectures de mémoire, se garde à part sur secteur et sur batterie. Une mise à jour de macOS repart de zéro. Le fichier, `engine/this-mac.sqlite` dans l'espace de l'app, est borné : 32 lignes par mesure, 64 Mo en tout. Le perdre coûte de la prudence ou une nouvelle mesure, jamais un résultat faux.

## Le décodeur, par bandes

<p align="center"><img src="images/engine-bands.svg" width="900" alt="Le latent traverse une chaîne de couches jusqu'à l'image. Chaque couche se calcule bande après bande le long de ses rangées, chaque bande lisant quelques rangées au-delà de ses bords. En dessous, le CPU écrit l'appel suivant pendant que le GPU calcule la bande en cours."></p>

À la fin du décodeur, les tenseurs d'une image sont les plus gros de tout le rendu. Chaque couche est donc une fonction appelée le long de l'image, bande après bande. Une bande lit les quelques rangées qu'il lui faut au-delà de ses bords, et les statistiques prises sur toute l'image passent d'une bande à l'autre : il n'y a pas de couture, et rien à fondre.

Quatre hauteurs de bande sont planifiées, et la plus haute qui tient est prise. Une image plus haute, ce sont plus d'appels des mêmes fonctions. Les couches qui lisent toutes les rangées, une attention, se calculent entières.

Deux appels sont en vol : le CPU écrit le suivant pendant que le GPU calcule celui en cours, et le GPU n'attend pas.

Les deux VAE de MiniMax font exception : ils décodent en tuiles qui se recouvrent, fondues comme le fait leur éditeur.

## L'app et son worker

<p align="center"><img src="images/engine-worker.svg" width="900" alt="Deux processus. L'app tient la fenêtre, la file, la bibliothèque et silicontrol ; le worker tient le moteur, les poids, Core AI et la limite de mémoire. Les demandes vont au worker, l'avancement et les images reviennent. En dessous, ce qui se passe quand le worker s'arrête."></p>

Le moteur ne tourne pas dans l'app mais dans `silicore-worker`, un processus à côté d'elle. Le budget borne ce seul processus, et s'il s'arrête, votre fenêtre, votre file et votre bibliothèque sont toujours là.

- **Un travail à la fois** : un rendu, une réécriture, un agrandissement, dans leur ordre.
- **Entre deux demandes, il prépare** : il chronomètre le format d'un bloc jamais vu et compile ce qu'il faudra au formulaire. Un rendu demandé entre-temps attend au plus le morceau en cours.
- **S'il s'arrête**, le rendu échoue et dit pourquoi ; la demande suivante lance un autre worker. Deux cas se reprennent tout seuls, une fois. Si le fusible arrête un décodage, le latent a été gardé, et un worker neuf le décode sans relancer le DiT. Si Core AI refuse de charger une fonction qu'il avait compilée, un worker neuf efface les compilations et reprend le rendu.
- **S'il ne dit rien pendant dix minutes** avec un travail en main, il est arrêté.
- **Un nouveau budget** lance un nouveau worker, une fois fini le travail en main.

## L'interface

Pour qui lit le code, les principaux types du moteur, tous publics :

| | |
|---|---|
| `Aicode`, `Flow` | écrire une fonction, opération par opération ; ou par son sens, sans format, que le moteur donne ensuite |
| `NeutralGraph`, `GraphBlock`, `GraphBands`, `GraphTraced` | un réseau publié en graphe neutre, et les blocs, les bandes et les fonctions simples qui en sont tirés |
| `GraphState` | les clés et les valeurs d'un modèle de langue, tenues d'un jeton au suivant |
| `Functions` | l'asset d'une fonction, écrit quand ses octets changent, chargé pour le GPU ou le Neural Engine |
| `SharedWeights`, `LowRank` | ce que lit un produit : des codes int8 ou des flottants ; le produit d'une LoRA à côté |
| `SafeTensors`, `GGUF`, `NVFP4`, `Weights`, `Recipe` | les fichiers publiés lus tels quels, chaque tenseur converti une fois en entrant en mémoire |
| `Arena` | un tas Metal par étage, chaque tenseur sur une page ; des surfaces pour le Neural Engine |
| `Stage` | un étage déclaré, planifié sous le budget, puis exécuté |
| `Block` | la boucle d'un transformeur : ses appels, ses rangées partagées, sa part suivie |
| `Bands`, `BandStage` | un réseau de couches sur des plans, calculé bande après bande |
| `Memory`, `FootprintWatch` | l'empreinte du processus, comme macOS la compte ; le fusible |
| `ThisMac` | ce que ce Mac a mesuré |
| `Preparation` | ce qu'il faudra à un rendu, compilé ou mesuré d'avance |
| `Stages`, `Ceiling` | ce que disent les étages en tournant ; chaque opération chronométrée seule, le moins qu'elle peut prendre sur ce Mac |

`silicontrol trace` montre ce qu'ont dit les étages du dernier rendu, `silicontrol ceilings` ce que prend seule chacune de ses opérations.

## Les chiffres

Les cinq modèles d'avant MiniMax H3, à 1024², 8 pas, graine 42, réglages par défaut de l'app, sous le budget par défaut. Tous en 0.40. Le temps est celui du rendu, le modèle chargé, le plus lent de deux rendus de suite ; entre parenthèses, le premier rendu, son chargement compris.

| | Mac mini M5 Pro, 64 Go · bf16 | Mac mini M5 Pro, 64 Go · int8 | M1 Pro, 16 Go · int8 |
|---|---:|---:|---:|
| Z-Image Turbo | 22,0 s | 15,7 s | 73,4 s (79,3) |
| Anima Turbo | 7,4 s | 7,1 s | 36,1 s (41,6) |
| Krea 2 Turbo | 42,6 s | 26,4 s | 115,9 s (131,3) |
| MOSS-Image, sous la LoRA DMD 8 pas | 21,6 s | 15,5 s | 71,4 s (78,1) |
| Qwen-Image-2.1 Turbo | 29,0 s | 17,9 s | 83,5 s (89,9) |

Les deux Mac ne calculent pas de la même façon : chacun mesure le format que son GPU calcule le plus vite, bloc par bloc, le Neural Engine à côté en f16. Le GPU du M1 Pro calcule le f16 presque deux fois plus vite que le bf16, et travaille donc en f16 sous la garde ([ce qui calcule chaque format](#ce-qui-calcule-chaque-format)).

Les temps de MOSS-Image sont ceux de ses 8 pas sans guidage sous la LoRA DMD de lodestones, que l'app propose de télécharger. Les 50 pas guidés de son éditeur, le défaut, sont ci-dessous, avec les modèles arrivés en 0.40, chacun en ses pas :

| 1024², Mac mini M5 Pro, 64 Go | bf16 | int8 |
|---|---:|---:|
| MOSS-Image, 50 pas guidés | 206,8 s | 148,5 s |
| Kromoss, 50 pas guidés | | 148,2 s |
| FLUX.2 klein 4B, 4 pas | 9,2 s | 6,5 s |
| FLUX.2 klein 9B, 4 pas | 19,9 s | 10,9 s |
| Ideogram 4.6, 12 pas | 50,1 s | 31,1 s |
| Qwen-Image-2.1 Turbo, une édition depuis une référence, 8 pas | | 23,2 s |

**MiniMax-H3-Image et MiniMax H3** ne sont proposés qu'en int8, à leurs propres tailles et pas. Au Mac mini M5 Pro, 64 Go, graine 42, réglages par défaut de l'app (Neural Engine allumé), sous le budget par défaut (46 Go) :

| Mac mini M5 Pro, 64 Go · int8 | le modèle chargé | avec le chargement |
|---|---:|---:|
| MiniMax-H3-Image, 2048², 6 pas | 35,9 s | 36,4 s |
| MiniMax-H3-Image, 4096², 6 pas | 224,3 s | 226,8 s |
| MiniMax H3, 5 secondes en 768 × 1344 avec leur son, 4 pas sous la LoRA turbo | 745,7 s | 747,8 s |
| MiniMax-H3-Image, une édition en 2048², une référence (0.34) | 75,7 s | |
| MiniMax-H3-Image, une édition en 2048², trois références, la première du genre (0.34) | 138,6 s | |

MiniMax H3 dans les 49 pas de son éditeur n'est pas encore chronométré ; le chiffre de la 0.34 était celui d'un autre DiT.

**Sous le budget d'un Mac de 24 Go**, 16 Go, MiniMax-H3-Image en 2048² garde les groupes de son DiT que le budget tient et lit les autres par l'anneau à chaque pas (32 des 50 gardés en 0.34), sous le budget et sans rien d'échangé (`silicheck h3-image memory`) : en 0.35, 36,5 s le modèle chargé, 40,2 s avec le chargement. Au Mac mini, cet anneau lit dans le cache des fichiers, que ses 64 Go tiennent : 36,5 s chargé sous 16 Go, 35,8 s sous 46. Un vrai Mac de 24 Go lit ces groupes sur son SSD : pas encore chronométré.

**La pile int8 lit environ moitié moins d'octets que la pile flottante**, sur le disque comme en mémoire, et là où le GPU multiplie l'int8 en int32, elle calcule aussi plus vite : au Mac mini, les cinq rendus ci-dessus prennent de 4 à 38 % de temps en moins en int8 qu'en bf16. Là où le budget ne tient pas les poids flottants, c'est la pile qui lit le moins.

Kandinsky ImageSR 2.0 agrandit une image de 1024² ×4 en 1 min 12 environ sur le même Mac mini. MOSS-Image Base n'a pas encore de temps publié.

Les autres Mac, ceux de 8 Go d'abord, attendent les rapports des machines elles-mêmes ; `silicontrol measure` prend les vôtres ([REMOTE-CONTROL.fr.md](REMOTE-CONTROL.fr.md#ce-qui-se-mesure)), et [ce formulaire](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml) les apporte ici.

## Face aux autres outils

- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI) ou [diffusers](https://github.com/huggingface/diffusers) en Python** : les mêmes modèles, les mêmes fichiers, sans environnement Python ni graphe de nœuds à câbler. Siliconed les implémente en natif et se vérifie contre diffusers et [transformers](https://github.com/huggingface/transformers) ; `silicontrol` couvre les scripts et l'automatisation.

## La vérification

Chaque étage (tokenizer, encodeur de texte, débruiteur, VAE) est comparé à l'implémentation de référence, diffusers et transformers, sur la même entrée. L'écart se mesure canal par canal, chaque canal rapporté à sa propre norme, pour qu'une faute confinée à un canal ne se cache pas dans un chiffre global.

**Deux piles sont jugées, celles que nous proposons** : un encodeur de texte, un DiT et un VAE installés ensemble, leurs formats lus dans leurs en-têtes. Un mélange à vous, ou un fichier dans un format d'aucune des deux, se rend sans être jugé.

- **La pile flottante se juge contre la référence exécutée en bf16**, l'arithmétique de ses poids. Là où un calcul fp64 du même étage existe, il sert de témoin : le moteur ne doit pas s'en écarter de plus que la référence bf16, plus 25 %.
- **La pile int8 se juge à l'encodeur de texte et au débruiteur, contre la recette int8 de son éditeur** (les produits int8 de ComfyUI pour les codes de ConvRot) sur les mêmes poids. Son rendu est contrôlé comme une image finie, son écart à l'image fp32 affiché sans être jugé : des pas libres en 8 bits bifurquent, et juger la bifurcation ne dirait rien du calcul.
- **MiniMax-H3-Image et MiniMax H3 ne sont proposés qu'en int8** : chaque étage qui lit leurs poids int8, l'encodeur de texte comme le DiT, se juge contre diffusers en float32 sur les mêmes entiers déquantifiés, avec pour barre les produits int8 de ComfyUI sur eux, plus 25 %. Le rendu de MiniMax H3, fait en 4 pas sous une LoRA turbo, est dit et pas jugé, comme celui de toute pile int8 : un film fini, son son dans son fichier, son PSNR contre ce rendu float32.
- **Ce qui est exact le reste** : le tokenizer, le bruit de la graine, le calendrier des σ, au bit près.

**Ces modèles vivent à la limite du bf16, et les contrôles le montrent.** Deux calculs bf16 fidèles s'écartent l'un de l'autre autant que chacun de la référence fp32, et le pire canal d'un pas varie de 0,7 à 2 fois d'un tirage à l'autre. Quelques mesures dépassent donc leur barre de quelques pour cent, et nous ne déplaçons pas la barre pour les faire passer : elles sont listées, avec leurs chiffres, dans [VERIFY.fr.md](VERIFY.fr.md). Ce qui arrêterait une version : une erreur globale nettement au-dessus de celle de la référence bf16, un étage exact qui ne l'est plus, une image fausse.

La comparaison est livrée : les scripts d'oracle de `App/tools/oracle/` et la commande `silicheck` la refont sur votre Mac, étape par étape, avec les empreintes de nos références pour y comparer les vôtres ; [VERIFY.fr.md](VERIFY.fr.md) dit comment, et ce que ça coûte. La mémoire est tenue à la même discipline : chaque contrôle dit aussi si la session a tenu dans ce que son plan annonçait. Le rédacteur (l'encodeur de texte de Qwen-Image-2.1 fait pour écrire, par ses graphes) est contrôlé de même : ses logits contre ceux de transformers sur les mêmes jetons, puis son décodage (`silicheck qwen-image-2.1 writer`).

## Construire depuis les sources

macOS 27 ou plus, Apple silicon, Xcode 27 ou plus. Les seuls Command Line Tools ne suffisent pas : leur SDK n'a pas les macros de SwiftUI, et les phrases de l'app sont compilées par `xcstringstool`, que seul Xcode fournit (`tools/app.sh` le dit et s'arrête).

Le dépôt tient deux paquets : `Engine/`, le moteur (module `SiliCore`), et `App/`, l'app, qui en dépend. Dans `App/Sources` : `SiliconedKit` tient les modèles, le rendu et la bibliothèque, `SiliconedApp` la fenêtre, `Silicontrol` et `SilicontrolHelp` la ligne de commande, `Verification` et `Silicheck` les contrôles contre la référence. Un modèle, c'est son manifeste, sous `SiliconedKit/Model/Manifests/`.

```
git clone https://github.com/gwenn-ha-dev/Siliconed && cd Siliconed
```

Chaque ligne ci-dessous part de la racine du dépôt.

```
cd Engine && swift build && swift test     le moteur et ses tests purs
cd App && swift build -c release           l'app, silicontrol et silicheck
cd App && swift test                       les tests purs de l'app, sans aucun poids
cd App && tools/app.sh                     construit .build/Siliconed.app et l'ouvre
cd App && tools/app.sh --no-open           construit seulement
cd App && tools/dmg.sh                     emballe l'app construite en .build/Siliconed-<version>.dmg
```

`swift test` ne demande rien d'autre : ni poids, ni Python. Les tests du moteur qui passent par le GPU de ce Mac sont à part : `cd Engine && SILICORE_METAL=1 swift test -c release --filter RunTests`.

Par défaut, l'app est signée ad hoc : elle tourne sur le Mac qui l'a construite. Pour la distribuer, signez-la avec votre Developer ID :

```
cd App && tools/app.sh --sign "Developer ID Application: <nom> (<équipe>)"
```

Si `SILICONED_NOTARY_PROFILE` nomme un profil de trousseau `notarytool`, l'app est aussi notariée et agrafée ; `tools/dmg.sh` signe et notarie alors l'image disque avec la même identité.
