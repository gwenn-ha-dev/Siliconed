[English](README.md) · Français

<p align="center">
  <img src="site/images/icon.svg" width="128" height="128" alt="L'icône de Siliconed">
</p>

<h1 align="center">Siliconed</h1>

<p align="center">
  <b>Gros modèles d'images, petit Mac, et Core AI d'Apple qui porte le plus lourd.</b><br>
  Douze modèles récents à poids ouverts, qui génèrent et retouchent des images, et font de petits films avec leur son, sur votre Mac, sans Python, sans serveur, sans cloud.
</p>

<p align="center">
  Gratuit et open source. macOS 27 ou plus, Apple silicon, à partir de 8 Go de mémoire (personne n'a encore chronométré un Mac de 8 Go) ; un premier modèle prend de 4 à 11 Go de disque en int8.<br>
  <a href="docs/APP.fr.md#quel-mac-pour-quoi">Quel Mac pour quoi</a> · <a href="#télécharger-un-dmg-rien-dexotique">Télécharger</a> · Chaque modèle a sa licence, certaines non commerciales : <a href="docs/APP.fr.md#les-modèles">modèle par modèle</a>
</p>

<p align="center">
  <a href="https://github.com/gwenn-ha-dev/Siliconed/releases"><img src="https://img.shields.io/github/v/release/gwenn-ha-dev/Siliconed?label=version&color=FF5E7A" alt="Dernière version"></a>
  <a href="https://github.com/gwenn-ha-dev/Siliconed/releases"><img src="https://img.shields.io/github/downloads/gwenn-ha-dev/Siliconed/total?label=t%C3%A9l%C3%A9chargements&color=FFB38A" alt="Téléchargements"></a>
  <a href="https://huggingface.co/gwenn-ha-dev/Siliconed"><img src="https://img.shields.io/badge/miroir-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Miroir sur Hugging Face"></a>
  <a href="https://github.com/gwenn-ha-dev/Siliconed/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/gwenn-ha-dev/Siliconed/test.yml?branch=main&label=tests%20unitaires" alt="Tests unitaires"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-blue" alt="Licence : Apache 2.0"></a>
</p>

<p align="center">
  <a href="docs/CORE-AI.fr.md"><img src="https://img.shields.io/badge/moteur-Core%20AI-6FF0E0?logo=apple&logoColor=black" alt="Moteur : Core AI"></a>
  <a href="docs/ENGINE.fr.md#la-mémoire-et-le-budget"><img src="https://img.shields.io/badge/Neural%20Engine-met%20la%20main%20%C3%A0%20la%20p%C3%A2te-6FF0E0" alt="Neural Engine : met la main à la pâte"></a>
  <img src="https://img.shields.io/badge/macOS-27%2B-black?logo=apple" alt="macOS 27+">
  <img src="https://img.shields.io/badge/Swift-6-F05138?logo=swift&logoColor=white" alt="Swift 6">
</p>

<p align="center">
  <a href="docs/APP.fr.md#les-modèles"><img src="https://img.shields.io/badge/mod%C3%A8les-12-FF5E7A" alt="12 modèles"></a>
  <img src="https://img.shields.io/badge/plus%20gros%20mod%C3%A8le-33%20Md%2C%20%C3%A9lagu%C3%A9%20%C3%A0%2020-FFB38A" alt="Plus gros modèle d'images : 33 milliards de paramètres, élagué à 20 dans le fichier rendu">
  <img src="https://img.shields.io/badge/langues-7-lightgrey" alt="7 langues">
</p>

![Sous un rideau qui glisse, quatre fois la même image : une photo de Krea 2 Turbo, une surfeuse bretonne aux longs cheveux roux cuivré, en planche sous une voile violette, puis redessinée par Qwen-Image-2.1 en affiche Art déco, en vitrail et en linogravure](docs/images/curtain.webp)

*Une photo de Krea 2 Turbo, puis redessinée par Qwen-Image-2.1 en affiche Art déco, en vitrail et en linogravure, un prompt chacune, comparées sous le rideau : la main change, l'image reste. Édition 0.40 · Dossen. Toutes les images de cette page et des docs sont générées par IA, par le modèle que nomme leur légende.*

## Core AI porte le plus lourd

Siliconed portait ses propres noyaux Metal, réglés puce par puce. Depuis la 0.30, il calcule sur **Core AI**, le runtime qu'Apple livre avec macOS 27 : Apple écrit et règle les noyaux pour chaque puce, le GPU comme le Neural Engine, et Siliconed garde ce qui est à lui — les modèles, leur mémoire, leur preuve. En int8, sur le même Mac mini M5 Pro, cinq modèles se rendent maintenant en 16 à 30 % de temps en moins qu'avec nos propres noyaux ; les premières semaines furent moins glorieuses. Toute l'histoire, addition comprise : **[Pourquoi nous parions sur Core AI](docs/CORE-AI.fr.md)**.

- **Apple écrit les noyaux ; Siliconed écrit les modèles.** Un modèle entre comme une donnée, le pipeline de son éditeur tracé en graphe et un court manifeste ; le moteur en écrit les fonctions Core AI. Aucun noyau à nous à entretenir, aucune table de puces ; le format que ce Mac calcule le plus vite se mesure une fois, sur le Mac lui-même : un Mac neuf ou un macOS neuf, et Core AI apporte ce qui lui va. [Le moteur](docs/ENGINE.fr.md#core-ai).
- **Le Neural Engine met la main à la pâte.** Là où le Neural Engine de ce Mac prend les blocs d'un modèle, sa part de chacun se trouve pendant que l'image se calcule, pas après pas, et passe à l'unité qui finit la première. Le GPU garde le format que ce Mac calcule le plus vite, celui du fichier ou le f16, et le Neural Engine calcule ses rangées à côté en f16 ; Neural Engine éteint, le GPU seul.
- **Les fichiers tels qu'ils viennent, dans le format qu'ils ont.** Un modèle, ce sont trois composants (un encodeur de texte, qui lit le prompt ; un DiT, qui dessine ; un VAE, qui en fait des pixels), chacun un fichier dont le format se lit dans l'en-tête : bf16, fp16, fp32, fp8, int8, int4, GGUF… Vous les choisissez composant par composant, et tout mélange se rend. Pour commencer, Siliconed propose deux piles à installer : les flottants de l'éditeur (bf16), ou des int8 publiés, à moitié moins de disque environ (les deux MiniMax n'existent qu'en int8). Rien à convertir. [Quels formats](docs/APP.fr.md#la-gestion-des-modèles).
- **Compilé d'avance, et c'est parti.** Core AI compile une fonction pour ses formes : Siliconed le lui fait faire au fond pendant que vous écrivez le prompt, si bien que le premier rendu ne l'attend plus, et la lumière de Core AI dit quand il compile. Z-Image sur un M1 Pro de 16 Go, en 0.40 : 79 s pour le premier rendu, chargement compris, 73 s ensuite.
- **Les LoRA à côté des poids, jamais fondues dedans**, pour que leurs petites retouches survivent aux codes int8.

## Gros modèles, petit Mac

Un modèle de 12,8 milliards de paramètres sur un Mac de 16 Go, ça sent la mauvaise idée. Par défaut, Siliconed se donne les ¾ de la mémoire du Mac moins 2 Go (réglable), et ne les dépasse pas : chaque rendu se planifie sous cette limite avant qu'un octet soit alloué. Un modèle trop gros pour elle garde les poids qui tiennent et lit les autres du disque pendant qu'il calcule ; ce que Core AI tient pour ses fonctions se lit en vol, chaque milliseconde ; une grande image se décode par bandes ; et ce qui ne tient vraiment pas est poliment refusé d'emblée. Depuis la 0.34, MiniMax-H3-Image, 33 milliards de paramètres élagués à 20 dans le fichier int8 de Comfy-Org, rend en 2048² sous la limite d'un Mac de 24 Go : il garde les groupes de son DiT que la limite tient et lit les autres à chaque pas, jamais au-delà de la limite, rien d'échangé (rendu au Mac mini sous une limite de 16 Go ; pas encore chronométré sur un vrai Mac de 24 Go). [Comment](docs/ENGINE.fr.md#la-mémoire-et-le-budget).

<p align="center"><img src="docs/images/budget.svg" width="900" alt="Un étage sous la limite de mémoire : le plancher, l'arène, l'anneau nourri par les fichiers publiés, les poids gardés, la part de Core AI lue en vol ; les rangées d'un bloc partagées entre le Neural Engine et le GPU."></p>

| 1024², 8 pas, en 0.40 | Mac mini M5 Pro, 64 Go · bf16 | M1 Pro, 16 Go · int8 |
|---|---:|---:|
| Z-Image Turbo | 22,0 s | 73,4 s |
| Anima Turbo | 7,4 s | 36,1 s |
| Krea 2 Turbo | 42,6 s | 115,9 s |
| MOSS-Image, sous la LoRA DMD 8 pas | 21,6 s | 71,4 s |
| Qwen-Image-2.1 Turbo | 29,0 s | 83,5 s |

*Le Mac mini sur la pile flottante, le M1 Pro sur la pile int8 sous sa limite de 10 Go ; le modèle chargé, la compilation faite. Les deux piles, les premiers rendus et comment prendre les vôtres : [Les chiffres](docs/ENGINE.fr.md#les-chiffres). MOSS-Image rend en 8 pas sous la LoRA que l'app propose de télécharger, comme ici, ou dans les 50 pas guidés de son éditeur : 206,8 s au Mac mini, 148,5 s en int8.*

Les nouveaux venus, au Mac mini, en bf16 à 1024² : FLUX.2 klein en ses 4 pas, 9,2 s pour le 4B et 19,9 s pour le 9B ; Ideogram 4.6 en ses 12 pas, 50,1 s.

La paire MiniMax (proposée en int8 seulement), au même Mac mini : MiniMax-H3-Image en 2048² en ses 6 pas, 35,9 s modèle chargé, et en 4096² en moins de 4 minutes. MiniMax H3 rend 5 secondes avec leur son en 4 pas sous une LoRA turbo que l'app propose de télécharger, 12 minutes environ en 768 × 1344, ou dans les 49 pas de son éditeur, bien plus longs et pas encore chronométrés.

## Ce que fait l'app

![La fenêtre de Siliconed avec une mer de tempête : une vague qui explose en tour d’écume blanche sur une île basse de granit, une femme aux cheveux roux qui regarde depuis le sable, et la ligne avec son prompt au pied de l’image](docs/images/window.jpg)

- **L'image d'abord.** La fenêtre est à elle. Une ligne posée dessus porte tout ce qu'un rendu demande, du prompt à **Générer**, et c'est toujours la recette de l'image que vous regardez : changez un mot, vous avez une nouvelle image, l'ancienne reste intacte.
- **Dessine à partir de texte, et retouche sur instruction.** Donnez à Qwen-Image-2.1 Turbo ou à MiniMax-H3-Image une image ou plusieurs et une phrase (« remplace le ciel nuageux par un ciel bleu »). Nommez un manteau, un chien ou un visage dans une photo, et écrivez « she wears @raincoat ». [Une édition, pas à pas](docs/APP.fr.md#une-édition-pas-à-pas).
- **Fait des films, avec leur son.** MiniMax H3 fait 5, 10 ou 14 secondes et leur bande-son stéréo à partir d'une description, ou d'une première image, d'une dernière, ou des deux. Les deux licences MiniMax, films et images 4K, ne sont accordées ni dans l'Union européenne, ni au Royaume-Uni, ni en Corée du Sud, ni aux États-Unis : ni les modèles ni ce qu'ils produisent ne peuvent y être utilisés.
- **Bracketing, comme un appareil photo.** Faites varier un mot, la graine, une LoRA, le guidage, même le fichier que lit le modèle : une image finie par case, rangées en grille, puis comparées côte à côte ou sous un rideau.
- **Écrit vos prompts.** **Réécrire** développe votre prompt dans le style que le modèle aime, **Décrire** écrit celui dont une image viendrait. Un assistant, en bêta et éteint par défaut, se débrouille avec « la même de nuit » : [par l'exemple](docs/APP.fr.md#lassistant-par-lexemple).
- **Prend vos propres fichiers.** Déposez sur la fenêtre une LoRA, un fine-tune, un encodeur de texte ou un VAE de Civitai ou de Hugging Face : reconnu à ce qu'il contient, gardé tel quel. [Pas à pas](docs/APP.fr.md#importer-une-lora-ou-un-fine-tune-pas-à-pas).
- **Local et privé.** Aucun filtre de contenu ajouté par l'app, rien de ce que vous faites n'est envoyé, sauf si vous demandez à [un autre de vos Mac](docs/APP.fr.md#calculer-sur-un-autre-mac) de calculer, par un lien chiffré.

Et aussi : une image de départ et sa force, des presets, l'agrandissement jusqu'à ×4, ce que chaque étage a coûté en temps et en mémoire (⌘I), sept langues, et [`silicontrol`](docs/REMOTE-CONTROL.fr.md) pour les scripts et les agents de code.

La visite de l'app : [docs/APP.fr.md](docs/APP.fr.md).

## Quel modèle pour quoi

<p align="center"><img src="docs/images/app-which-model.fr.svg" width="900" alt="Quel modèle pour quel besoin : une image vite, Z-Image Turbo, FLUX.2 klein 4B ou 9B ; une belle image, Krea 2 Turbo ; illustration et anime, Anima Turbo ; des lettres ou une affiche, Ideogram 4.6 ; une longue description, MOSS-Image ou Kromoss ; modifier une image, Qwen-Image-2.1 Turbo ; une très grande image, MiniMax-H3-Image ; un film avec son son, MiniMax H3. Chacun avec ses pas, sa taille en int8 et sa licence."></p>

Vous hésitez ? Commencez par Z-Image Turbo en int8. Le reste, modèle par modèle : [Quel modèle pour quoi](docs/APP.fr.md#quel-modèle-pour-quoi), [quel Mac pour quoi](docs/APP.fr.md#quel-mac-pour-quoi), [quel format choisir](docs/APP.fr.md#quel-format-choisir).

## Vérifié contre les modèles d'origine, avec un brin de manie

Un développeur et une règle têtue : un résultat qu'on ne peut pas comparer au code d'origine n'est pas livré. Chaque étage est comparé, canal par canal, à l'implémentation de référence (diffusers / transformers) dans l'arithmétique des poids, et la pile int8 aux produits int8 de ComfyUI. Les deux piles que nous proposons sont jugées ; un mélange à vous se rend sans être jugé. Les barres se fixent avant la mesure et ne bougent pas. Refaites les contrôles vous-même : [VERIFY.fr.md](docs/VERIFY.fr.md).

## Télécharger (un .dmg, rien d'exotique)

L'app, signée et notarisée, est distribuée en `.dmg` sur la page [Releases](https://github.com/gwenn-ha-dev/Siliconed/releases) ; la même image, octet pour octet, est sur [Hugging Face](https://huggingface.co/gwenn-ha-dev/Siliconed). Ouvrez-la et glissez Siliconed dans Applications. Prérequis : macOS 27 ou plus, Apple silicon. Rien n'est préinstallé : vous choisissez les modèles depuis l'app, vous lisez chaque licence, et c'est seulement ensuite qu'un octet se télécharge. Une exception : le modèle d'image d'Ideogram 4.6, que vous téléchargez vous-même, son éditeur demandant un compte Hugging Face. La 0.40 est l'édition Dossen, du nom d'une plage de Santec, en Bretagne. Pour la construire vous-même : [Construire depuis les sources](docs/ENGINE.fr.md#construire-depuis-les-sources) ; Xcode 27 ou plus est requis.

## Documentation

- [docs/APP.fr.md](docs/APP.fr.md) : l'app en détail : la ligne, la pellicule, créer, éditer, écrire des prompts, séries, gérer les modèles, réglages, vie privée.
- [docs/CORE-AI.fr.md](docs/CORE-AI.fr.md) : pourquoi Core AI : la bascule en chiffres, le pari, notre façon de nous en servir, ce que ça coûte, et des conseils si vous construisez dessus.
- [docs/ENGINE.fr.md](docs/ENGINE.fr.md) : le moteur : Core AI, la mémoire et sa limite, les chiffres, la vérification, la construction depuis les sources.
- [docs/VERIFY.fr.md](docs/VERIFY.fr.md) : vérifier les résultats contre la référence sur votre Mac.
- [docs/REMOTE-CONTROL.fr.md](docs/REMOTE-CONTROL.fr.md) : `silicontrol`, protocole et fonctionnement interne.
- [docs/RELEASE-NOTES.fr.md](docs/RELEASE-NOTES.fr.md) : ce qui change à chaque version.
- Les issues : [bug, idée](https://github.com/gwenn-ha-dev/Siliconed/issues/new/choose) (en anglais). Les temps de votre Mac sont les bienvenus, ceux des 8 Go d'abord : [une commande, un formulaire](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml).

## Crédits

Les modèles appartiennent à leurs éditeurs (listés dans [Les modèles](docs/APP.fr.md#les-modèles)), chacun sous sa propre licence. Les implémentations de référence sont [diffusers](https://github.com/huggingface/diffusers) et [transformers](https://github.com/huggingface/transformers), de Hugging Face, et [ComfyUI](https://github.com/comfyanonymous/ComfyUI) pour les produits int8 ; les poids int8 sont ceux de [Comfy-Org](https://huggingface.co/Comfy-Org), de [Bedovyy](https://huggingface.co/Bedovyy/Anima-INT8) et de [Disty0](https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-int8), de [Botoni](https://huggingface.co/Botoni/Flux-2-Klein-INT8-ConvRot-Collection) et d'Ideogram ; le rééchantillonnage des images reproduit le Lanczos de [Pillow](https://github.com/python-pillow/Pillow) au bit près. Les LoRA et les fine-tunes viennent de la communauté, sur [Civitai](https://civitai.com) et [Hugging Face](https://huggingface.co) ; la LoRA qui ramène MOSS-Image à 8 pas est la [LoRA DMD](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) de lodestones.

## Licence

Le code est sous [licence Apache 2.0](LICENSE). Les poids des modèles ne font pas partie de ce dépôt : chacun est téléchargé par vous, sous sa propre licence, que l'app affiche avant de l'installer. Code et polices venus d'autres projets : [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
