[English](RELEASE-NOTES.md) · Français

# Siliconed — notes de version

## 0.40 · Dossen

Les colonnes ont disparu. La fenêtre, c'est désormais votre image, bord à bord, avec, posée sur son bas, une ligne qui dit comment elle a été faite. Cinq modèles de plus, des fichiers pris dans le format où ils arrivent, une seconde façon d'agrandir, des vidéos plus longues et, si vous le demandez, un assistant.

Rhossili a fait son temps. Dossen est une plage de Santec, en Bretagne, où le sable découvre loin quand la mer est basse.

### En venant de la 0.35

- **Votre bibliothèque est lue telle quelle.** Deux fichiers de la 0.35 ne se lisent plus et sont proposés à la suppression : l'ancien DiT de MiniMax H3 et la LoRA DMD de MOSS-Image. Celle-ci est devenue une LoRA ordinaire, que l'app retélécharge (1,2 Go) si vous voulez retrouver vos 8 pas.
- **MOSS-Image prend 50 pas** tant que vous n'ajoutez pas cette LoRA : environ dix fois plus long (207 s contre 22, en bf16 au M5 Pro).
- **Une LoRA qu'une version précédente prenait peut être refusée**, quand elle ne peut pas s'appliquer en entier : la fenêtre Modèles la liste, avec la raison.
- Le premier rendu de chaque modèle recompile et remesure.
- **Encore en 0.30 ?** Sur certains Mac, elle quitte au lancement dès qu'une version plus récente existe : téléchargez celle-ci et mettez-la à sa place.

### L'image au centre

- **Une ligne pour demander un rendu.** Le prompt, **+** pour les images, puis les réglages en mots (modèle, LoRA, pas, taille, graine), ce que le rendu coûtera, le nombre d'images et **Générer**. Un clic sur un mot ouvre ce réglage seul ; **Tous les réglages…** (⌥⌘R) les étale dans un panneau à poser à côté de l'image ou sur un autre écran.
- **La ligne tient la recette de ce que vous regardez.** Ouvrez une image : son prompt, son modèle, ses réglages et sa graine y sont. Changez quoi que ce soit et c'est une nouvelle image : la ligne le dit, et ⌘Z ou **Revenir à sa recette** y renonce.
- **La pellicule, comme dans Photos.** Un zoom arrière depuis l'image montre toute la session, la plus ancienne d'abord, rendus en attente compris. Une **étoile** (la touche **.**) met des images de côté : montrez-les seules, et vider la pellicule les épargne. Deux à quatre images se comparent, avec ce qui change de l'une à l'autre écrit dessous. ([#24](https://github.com/gwenn-ha-dev/Siliconed/issues/24), merci à caleb-reyes-op)
- **Les presets.** La ligne telle qu'elle est réglée, sous un nom : modèle, fichiers, LoRA, pas, guidage, solveur, taille, jamais le prompt, la graine ni une image. Un preset s'exporte en fichier et se redépose.
- **Le bracketing va plus loin.** Après les graines, les mots du prompt, les LoRA et l'image de départ, le ± jaune fait varier le guidage et le fichier du DiT : la même image sort en int8 et en bf16, côte à côte.
- **Informations** (⌘I) pose sur l'image ce qu'elle a coûté : une rangée par étage, avec son temps, sa mémoire, son fichier, et qui l'a calculé, le GPU, le Neural Engine ou les deux.

### Cinq nouveaux modèles

- **Ideogram 4.6**, pour le lettrage, les affiches et les mises en page, à partir d'un prompt ordinaire ou d'une légende JSON qui place chaque élément ; 12 pas. Son éditeur ne remet le modèle d'image qu'à un compte qui a accepté sa licence : vous téléchargez ce fichier-là vous-même et l'importez, l'app va chercher le reste. Licence Ideogram Non-Commercial (usage commercial sous 1 M$ de revenu annuel). ([#26](https://github.com/gwenn-ha-dev/Siliconed/issues/26), merci à switchpants)
- **FLUX.2 klein 4B et 9B**, en 4 pas. Le 4B est sous Apache 2.0, le 9B sous la licence FLUX Non-Commercial.
- **MOSS-Image Base** et **Kromoss** (le fine-tune qu'en a tiré lodestones), tous deux sous Apache 2.0, en 50 pas avec guidage.
- Ideogram 4.6 et FLUX.2 klein rendent à partir d'un texte ou d'une image de départ ; leur édition n'est pas encore proposée.

### Pas que du turbo

- **MOSS-Image rend comme son éditeur** : 50 pas à un guidage de 3, deux évaluations par pas. En bonus, 8 pas sous la LoRA DMD de lodestones, que l'app propose maintenant de télécharger en un clic. MiniMax H3 fait de même : les 49 pas de son éditeur, ou 4 sous une LoRA turbo.
- **Le guidage** est dans la ligne pour les modèles qui guident (les MOSS-Image et Kromoss), de 1 à 10. Il n'y a pas de champ de prompt négatif.
- **Une LoRA distillée apporte ses pas** quand le nom de son fichier les dit, avec sa force et, sur un modèle qui guide, un guidage de 1. Les pas et les solveurs (Euler a, DPM++ 2M, UniPC, sur les modèles qui les prennent) ne sont plus des options bêta.

### Vos fichiers, composant par composant

- **Un encodeur de texte, un DiT et un VAE font trois fichiers, chacun dans son format**, lu dans son en-tête et jamais dans son nom. Choisissez-les un à un : tout mélange se rend. Nos deux piles, `float` et `int8`, sont celles que nous contrôlons contre la référence ; vos mélanges, à vous de les juger.
- **Plus de formats lus** : GGUF (q5 et au-dessus calculé en bf16 ; surtout en q4 et moins, requantifié en int8 à la lecture, et le menu le dit), NVFP4, l'int4 et les 3 à 6 bits groupés de ComfyUI, les DiT qui gardent q, k et v à part. Les encodeurs de texte et les VAE s'importent aussi, plus seulement les DiT et les LoRA ; un encodeur publié sans sa partie vision emprunte celle de l'encodeur installé.
- **Le fp8 se calcule en int8.** Un DiT ou un encodeur de texte en fp8 à une seule échelle par matrice est quantifié en int8 à la lecture, en mémoire, le fichier inchangé, comme le NVFP4 ; à côté de couches en flottants il se déplie en bf16. Un VAE en fp8 reste calculé en bf16.
- **Les fine-tunes** s'importent aussi pour Ideogram 4.6, FLUX.2 klein et MiniMax H3.

### Agrandir en redessinant

- **Agrandir › Détaillé ×1, ×2, ×4** avec Kandinsky ImageSR 2.0 (MIT), un modèle à part, installé depuis la fenêtre Modèles. Il redessine le détail tuile par tuile, avec une **Créativité** de 0 à 8, attend dans la file et s'arrête comme un rendu. Il prend aussi vos propres photos. La ×4 rapide d'Apple reste. Une image de 1024 × 1024 en ×4 prend environ 1 min 12 sur un M5 Pro.

### MiniMax H3 et H3-Image

- **Des vidéos de 5, 10 ou 14 secondes**, avec leur son. Exportez-en une en HEVC, H.264 ou ProRes, quel que soit le format de son rendu, et son son seul en WAV ou en M4A. Le lecteur ne couvre plus l’image : un clic lance ou arrête la vidéo.
- **Le DiT de l'éditeur** remplace la distillation en 8 pas de la 0.34 : 49 pas par défaut, et c'est long, ou 4 avec la LoRA turbo que l'app propose. C'est un nouveau fichier à télécharger (21 Go) ; l'ancien est proposé à la suppression.
- **Fini la limite à trois images.** Une édition, avec MiniMax-H3-Image comme avec Qwen-Image-2.1, prend autant d'images que son encodeur de texte en lit ; au-delà, elle est refusée avant d'entrer dans la file, chiffres à l'appui. ([#29](https://github.com/gwenn-ha-dev/Siliconed/issues/29), merci à phrozen)
- **Une consigne courte** donnée à H3-Image est maintenant développée par le rédacteur, les images sous les yeux.
- Les deux licences excluent toujours des territoires : elles sont accordées hors de l'Union européenne, du Royaume-Uni, de la République de Corée et des États-Unis. Lisez-les avant d'installer.
- Ni l'un ni l'autre n'est plus en bêta.

### Le rédacteur, et un assistant si vous en voulez un

- **Réécrire** est à côté du prompt, son texte apparaît à mesure qu'il s'écrit, et il voit désormais l'image de départ de la ligne. Environ 24 jetons par seconde sur un M5 Pro, une fois la demande lue.
- **L'assistant**, en bêta et éteint tant que vous ne l'allumez pas dans les Réglages (il lui faut le rédacteur) : ⌘K, et dites ce que vous voulez avec vos mots. Il choisit le modèle, les LoRA et la taille parmi ce qui est installé, écrit le prompt et règle la ligne. Il part de l'image à l'écran (« la même de nuit »), agit sur les images (recadrer, agrandir, étoiler, enregistrer, annuler) et enchaîne plusieurs étapes après Retour ; pour le reste, il dit où le faire. Ses consignes sont à vous, jusqu'à en faire une simple conversation. Il tourne sur votre Mac, comme le reste.
- **Réglages › Rédacteur** montre ce qu'on dit au rédacteur et à l'assistant, à changer ou à restaurer.

### silicontrol

- `ask`, `line`, `preset`, `star`, `information` et `compare` sont nouvelles, comme `lora note` (ce que fait une LoRA, dit à l'assistant), `gesture` (clics et touches, pour les scripts qui essaient la fenêtre), `ceilings` (le moins que chaque opération du dernier rendu peut prendre sur ce Mac) et `witness` (si le Mac a ralenti depuis) ; `add` prend `--guidance` et `--seconds`. `set` règle désormais toute la ligne (modèle, pas, taille, graine, LoRA, le fichier de chaque composant), et `enlarge --detailed` redessine depuis un terminal. `silicontrol help all` liste toutes les commandes.

### Sous le capot

- **Un modèle est désormais une donnée** : un manifeste et le pipeline de son éditeur tracé en graphe, d'où le moteur tire chaque calcul. Le code écrit à la main pour chaque modèle a disparu.
- **Le VAE en 16 bits** se calcule en bf16 ou en f16, selon ce que ce Mac fait le plus vite.
- **Temps** au Mac mini M5 Pro, 1024², 8 pas, le modèle chargé, 0.35 → 0.40 : en bf16, Z-Image 22,8 → 22,0 s, Anima 7,9 → 7,4, Krea 2 46,5 → 42,6, MOSS-Image sous sa LoRA 8 pas 23,4 → 21,6, Qwen-Image-2.1 29,3 → 29,0 ; en int8, 16,9 → 15,7 s, 7,4 → 7,1, 26,5 → 26,4, 19,4 → 15,5, 19,4 → 17,9. Le M1 Pro de 16 Go et les nouveaux venus : [Les chiffres](ENGINE.fr.md#les-chiffres).
- **La fenêtre Machine** se lit d'un coup d'œil : une couleur par rôle, trois chiffres en tête. Le réglage Augmenter le contraste est suivi partout.

### Rendre sur un autre Mac

- **Ce que la fenêtre fait ici, elle le fait là-bas** : Réécrire et Décrire par le rédacteur de l'autre Mac, vos presets, rendre ensuite ou tout de suite, modifier un rendu qui attend, Agrandir › Détaillé, installer le rédacteur et l'agrandisseur. Restent à part l'assistant (et `silicontrol ask`), et ce que l'autre Mac est seul à faire de son disque (ouvrir, déplacer ou montrer sa bibliothèque, libérer les fichiers qu'elle ne lit plus, effacer ce que Core AI a compilé). Vos rendus ne passent jamais devant ceux d'un autre Mac.
- **`silicontrol` suit** : `install`, `import`, `uninstall`, `trace`, `ceilings` et `witness` agissent sur le Mac que vous suivez. Un retrait attend toujours un clic là-bas.
- Les deux Macs en 0.40.

### Retiré

- **Le rack, ses câbles, la colonne d'historique, l'Atelier de prompts et l'inspecteur de la chaîne.** La ligne, la pellicule et Informations prennent leur place ; `silicontrol rack` part avec eux, et ⌥⌘R ouvre désormais Tous les réglages.
- **Les interrupteurs du Neural Engine et du Verre.** Le moteur décide seul de ce que prend le Neural Engine (`silicontrol set neural-engine off` l'interdit encore, pour un diagnostic, jusqu'à ce que l'app quitte).
- **L'interrupteur Écrire les prompts courts** : ils sont toujours développés ; le couper passe désormais par `silicontrol set short-prompts off`.
- **Standard et Compacte**, comme noms et comme versions entières : ce sont maintenant des fichiers, `float` et `int8`. Dans vos scripts, `--standard`, `--compact` et `--variant` deviennent `--float`, `--int8` et `--stack`, `variant` devient `stack` dans les réponses de `silicontrol`, et `set glass` disparaît.
- La commande `siliconed` d'une construction depuis les sources : `silicheck` pour les contrôles, `silicontrol measure` pour les temps.

### Corrigé

- **Un long texte sans espace** ne gèle plus la fenêtre.
- **Un calcul cassé est signalé**, pas enregistré comme une image : un texte encodé ou un décodeur qui sort des nombres non finis fait échouer le rendu.
- **Une fonction compilée que Core AI refuse de charger** est effacée et recompilée, et le rendu repart, une fois.
- **Un rendu attend** la fin de celui d'un autre programme au lieu d'échouer.
- **Les imports** lisent chaque fichier en entier ou le refusent, deux fichiers de même nom sont tous deux gardés, et un fichier verrouillé dans le Finder s'importe.
- **Vos fichiers sont mieux protégés** : déplacer la bibliothèque ne retire que ce qui a été copié, et désinstaller un modèle dont le dossier est un lien n'efface jamais ce qu'il y a derrière.
- **Entre deux Macs**, redémarrer le Mac prêteur ne fait plus perdre les images que votre fenêtre tient.
- **Annuler un retrait** remet chaque image à sa place, même si un rendu a fini entre-temps.
- Un serveur de téléchargement occupé (429) est redemandé après le délai qu'il indique ; une image glissée dans le Finder compte comme enregistrée.

## 0.35.1 · Rhossili

Deux corrections.

- **Une longue pile de LoRA n'empêche plus d'enregistrer une image.** Un nom de fichier reste désormais sous 200 octets : les LoRA y sont écrites entières tant qu'elles tiennent, les autres deviennent `lora+N-<empreinte>`, si bien que deux piles différentes ont toujours deux noms différents ; la taille, la graine et les variations restent à la fin, et le PNG garde toute la pile. Tous les enregistrements le suivent : Enregistrer…, Exporter…, Enregistrer chaque image dans…, `silicontrol save` et `add --out`. ([#27](https://github.com/gwenn-ha-dev/Siliconed/issues/27), merci à caleb-reyes-op)
- **Un long prompt collé ne déborde plus sur les boîtes du dessous**, et ne fige plus la fenêtre. Le champ mesure sa hauteur sur une copie de son texte, jamais sur le champ affiché : la barre de défilement de la colonne qui apparaît ne le laisse plus à sa hauteur minimale. ([#28](https://github.com/gwenn-ha-dev/Siliconed/issues/28), merci à phrozen pour l'analyse)

## 0.35 · Rhossili

Presque rien de neuf à l'écran cette fois : la 0.35 se passe sous le capot. Le moteur est récrit sur des chemins plus simples : chaque modèle donne sa recette et rien d'autre, et le moteur choisit comment la calculer, étage par étage, sur votre Mac. Autour : le rédacteur du Mac que vous suivez, le calcul de la machine dessiné en direct, et la dette accumulée, payée.

Toujours sur le sable de Rhossili, à marée basse, la plage nettoyée.

### Le moteur, plus simple

- **Un modèle donne sa recette, le moteur choisit l'arithmétique.** Chaque modèle est écrit une fois, ses étapes sans aucun format de nombre. Sur chaque Mac et pour chaque bloc, le moteur mesure si le GPU le calcule plus vite dans le format du fichier (bf16 pour la Standard, codes int8 pour la Compacte) ou en f16 sous sa garde, une fois, à la préparation, et s'y tient : un Mac mini M5 Pro et un M1 Pro de 16 Go ne calculent plus le même modèle de la même façon, chacun de celle qui va le plus vite chez lui, jamais sous la précision de la référence.
- **La Standard à côté du Neural Engine.** La 0.34 l'avait laissée de côté ; la 0.35 l'y met. Le Neural Engine prend sa part des rangées d'un bloc en f16 pendant que le GPU garde son format, et la part se déplace pas à pas pendant le rendu, vers le partage qui doit finir le premier. Le GPU seul est une part comme les autres, gardée là où il gagne.
- **Le moteur regroupe lui-même les étapes d'un modèle** en fonctions Core AI, et ne coupe que là où une étape lit en entier ce qui précède ou là où l'unité change : un modèle écrit ses étapes aussi fines que leur sens le veut, sans rien payer.
- **Dans la limite de mémoire, même la plus petite.** Sous une limite de 4 Go, les rendus qui s'y arrêtaient vont maintenant au bout, dedans, au Mac mini comme au M1 Pro de 16 Go ; ceux qui ne peuvent pas y tenir (Krea 2 et MOSS-Image en Standard) sont refusés avant tout calcul, avec leur chiffre.
- **Un fine-tune au DiT plus profond s'importe dans toutes les familles** : la profondeur se lit dans son fichier.
- **Les LoRA de Krea 2 qui adaptent ses bords** (`img_in`, le projecteur de la fusion du texte, `txt_in`) se calculent à côté de leurs produits au lieu d'être refusées.

### Le rédacteur, où qu'il soit

- **Réécrire et Décrire sur le Mac que vous suivez** : en suivant un autre Mac, le prompt est écrit par le rédacteur de ce Mac, jeton par jeton dans le champ, et l'image y est décrite ; ils attendent pendant que ce Mac rend, et un rendu qui y démarre les arrête.
- **Le rédacteur s'installe seul** : Qwen3-VL-8B, Standard ou Compacte, sa licence lue d'abord, sans Qwen-Image-2.1. Réécrire, Décrire et les prompts courts de MiniMax-H3-Image marchent avec lui seul ; Qwen-Image-2.1 installé ensuite ne le retélécharge pas.
- **Un prompt sorti de Réécrire est rendu tel quel**, sans être récrit une seconde fois avant que MiniMax-H3-Image le lise.

### MiniMax-H3-Image à 2048² (issue 20)

- **À 2048², la peau et les tissus peuvent sortir croûteux**, à toutes les graines essayées. Le modèle est au mieux autour de 16 mégapixels, de l'aveu de son éditeur, et 2048² est le bas de sa plage : sa fiche conseille désormais la 4096². Générer propose aussi, dans une seconde zone, le contournement de la communauté, dit à l'écran comme tel : le même prompt rendu en édition d'une image noire, qui dessine à 2048² un visage nettement plus propre. Toujours en bêta.

### La fenêtre Machine

- **Le débit de calcul, en direct** : le moteur répartit le travail de chaque appel sur des tranches de 20 ms, et la fenêtre Machine dessine les TFLOP/s à côté de la mémoire pendant le rendu, chaque unité en une aire, à travers un autre Mac comme dans `silicontrol trace`. Le temps d'un rendu ne change pas, mesuré avant et après.
- **Les copies des poids du Neural Engine** apparaissent dans la trace comme des étapes du CPU, avec ce que le Neural Engine les a attendues.

### Séries, LoRA, sujets

- **Une série qui fait varier le solveur ou la force de l'image de départ se rend d'une traite**, comme les graines : un DiT, un décodeur, chaque case menée par son propre solveur.
- **Plus de limite au nombre de LoRA** : autant que la limite de mémoire en tient ; au-delà, le rendu est refusé avant de partir, en disant pourquoi.
- **Une force de LoRA tapée dépasse la plage du curseur** (0 à 1,5, −1,5 à 1,5 avec l'option Bêta), comme `silicontrol add --lora nom:force` le permettait déjà : une seule règle pour les deux.
- **Les sujets nommés se montrent sous tous les modèles**, en pointillés quand le modèle ne lit pas d'image, et chacun porte au survol la ✕ des autres images.

### Retiré

- **Le Détail** (Normal · Plus · Maximum). Rejugé aux tailles que rendent les modèles, 1024², il changeait certaines images plus qu'il ne les affinait : il quitte le rack, `silicontrol` (`--detail`), les grilles et les séries. Une image qui le porte se relit comme avant.

### Corrigé

- **Un modèle n'est dit préparé que quand toute sa préparation a tourné** : une pièce échouée ou effacée le laisse à préparer, une autre version installée se prépare à nouveau, et l'effacement des compilations retire la marque.
- **Le décodeur de MiniMax-H3-Image se prépare sur le latent qu'il décode**, pas sur la grille du DiT, et la tour de vision de ses références se prépare aussi.
- **Sur un lien coupé avec un autre Mac**, Arrêter, Retirer, une suppression et une réponse de licence perdus le disent, et ⌘Z ne les enregistre pas. Annuler arrête un DiT encore en train de s'ouvrir.
- **Prompt du modèle** s'ouvre dans l'inspecteur au premier clic.
- Les boucles qui interrogeaient toutes les 100 à 500 ms (le calcul, le déplacement de la bibliothèque, l'Atelier de prompts, le rédacteur) observent désormais.

### Rendre sur un autre Mac

- Les deux Mac en 0.35.

## 0.34 · Rhossili

MiniMax H3 est sur votre Mac. Les deux : **MiniMax-H3-Image**, le modèle d'image de 33 milliards de paramètres qui veut 4 mégapixels et plus et lit une pleine page de description, et **MiniMax H3**, le modèle vidéo qui écrit sa propre bande-son. Le même tronc de DiT, le même encodeur de texte de 32 milliards de paramètres, écrits une fois dans le moteur pour les deux. Une image 2048² en moins de 40 secondes sur un Mac mini, un film de 5 secondes avec son son en moins de 8 minutes, les deux sous la limite de mémoire de Siliconed, rien envoyé nulle part. Les deux sont en bêta : ils sont neufs ici, et ils vont bouger.

Toujours sur le sable de Rhossili. Cette fois, la marée a apporté du gros.

### MiniMax-H3-Image (bêta)

- **Il commence à 2048².** Le modèle ne dessine rien sous 4 mégapixels, par choix de son éditeur : Siliconed n'offre que ses tailles à lui, deux par proportion, de 2048² jusqu'à son 4K de 16 mégapixels (Format en deux échelles allumé, la rangée 4K apparaît, pour ce seul modèle). Au Mac mini M5 Pro, en Compacte, 6 pas : **2048² en 38,5 s** modèle chargé, 42,8 s avec le chargement ; **4096² en 4 minutes environ** (228,6 s, le premier).
- **Il tient sous la limite d'un Mac de 24 Go.** Rendu sous une limite de 16 Go, celle d'un Mac de 24 Go : le moteur garde 32 des 50 groupes du DiT et lit les 18 autres par son anneau à chaque pas, 37,7 s au Mac mini, jamais au-delà de la limite, rien d'échangé. Sur un vrai Mac de 24 Go, ces groupes viennent du SSD et non du cache de fichiers : pas encore chronométré là. Vos rapports sont les bienvenus.
- **Les 6 pas de l'éditeur lui-même**, ses têtes par pas et son planning, sur les poids int8 de Comfy-Org (le DiT, et Qwen3-VL-32B coupé après sa 50ᵉ couche, comme le modèle le lit). Chaque étage contrôlé contre diffusers avant qu'on fasse confiance à un pixel ([Vérification](VERIFY.fr.md)).
- **L'édition, avec jusqu'à trois images.** Déposez une à trois images dans la boîte Images et dites ce qui change : « <Picture 1> » et ses sœurs, comme MiniMax les écrit. Une référence en 2048², 75,7 s ; trois, 138,6 s. Une édition trop longue pour le modèle (au-delà de ses 4 096 jetons de texte, une large panoramique y suffit) est refusée avant le rendu, avec sa raison.
- **Un prompt court est d'abord écrit.** Le service de MiniMax récrit chaque prompt en description détaillée avant que le modèle le lise, et le modèle montre pourquoi : en 2048², le même sujet en 11 à 92 jetons sortait avec des mains fausses, à 168 jetons et plus il sortait propre. Alors, comme MiniMax, un prompt de moins de 200 jetons passe par le rédacteur de l'Atelier de prompts avant le rendu, dans le style sur lequel le modèle a été entraîné (`silicontrol` donne ce que le modèle a lu sous `model_prompt`). Allumé par défaut : Réglages › Atelier de prompts › Écrire les prompts courts, ou `silicontrol set short-prompts` ; éteint, un prompt de moins de 150 jetons est refusé plutôt que mal rendu.
- **Vos LoRA** : ceux d'ai-toolkit, sur les blocs et le raffineur. **Les aperçus des pas**, comme tous les modèles.
- En Compacte seulement (50 Go environ sur le disque). **Licence MiniMax-H3-Image Community** (commerciale sous 1 M$ de chiffre d'affaires annuel, exclusions territoriales), montrée en entier avant l'installation : lisez-la, elle dit où le modèle peut servir. Aucune image de lui dans ces notes ni sur le site, exprès.

### MiniMax H3 : la vidéo, avec son son (bêta)

- **Un petit film et sa bande-son à partir d'une description** : 5 secondes, 124 images à 24 par seconde, un son stéréo à 32 kHz, générés ensemble par le même DiT, en 896 × 512 et 1024 × 512, leurs portraits, et des carrés de 672² et 704². Au Mac mini M5 Pro, 1024 × 512 avec son son : **7 min 39 s** (459 s ; 8 pas d'environ 49 s, puis 54 s pour décoder et écrire le film, en ProRes 422 HQ).
- **À partir d'une image, ou entre deux.** Donnez une première image, une dernière, ou les deux : la vidéo part de là, finit là, ou voyage de l'une à l'autre. Une édition de Qwen-Image-2.1 fait une belle dernière image pour son propre original.
- **Écrite comme vous la voulez** : un MP4 en HEVC et AAC par défaut, en H.264 pour être lu partout, ou du ProRes 422 HQ dans un .mov pour le montage, choisi avant le rendu ; le son peut s'enregistrer seul en .wav. La vidéo vit en mémoire comme une image, rien d'écrit sur le disque sans votre geste.
- **Les 8 pas sont ceux de Wuli**, distillation du DiT de l'éditeur (en int8 par sandpies) : une recette de la communauté, d'où la bêta, jusqu'à ce que MiniMax publie la sienne. Vos LoRA aussi (ceux de musubi-tuner).
- En Compacte seulement. **Licence MiniMax H3 Community** (commerciale sous 20 M$, exclusions territoriales), montrée en entier avant l'installation. Aucune vidéo de lui publiée par nous non plus.

### Vos réglages, gardés (issue 21)

- **Chaque modèle garde ses réglages** : ses LoRA et leurs forces, ses pas, son solveur, sa taille, retrouvés quand vous y revenez et au lancement suivant ; le dernier modèle se rouvre. Jamais le prompt, la graine ni les images : c'est ce que vous avez fait, ça reste incognito. Un LoRA déplacé, un modèle désinstallé, un solveur ou une taille qui ne sont plus offerts : retirés sans bruit, le reste gardé.
- **Une taille par proportion et mégapixels** : le champ de la taille lit `21:9@1.5` et calcule les côtés, au multiple du modèle (1920 × 832 pour Qwen-Image-2.1). `silicontrol add` et `grid` le lisent aussi.
- **« Personnalisé » une seule fois** : une taille hors de la table montre un menu, pas deux.

### Comparer (issue 22)

- **Une édition contre son original a les trois façons de deux images** : Côte à côte, Rideau, Alterner, le même choix mémorisé, le sélecteur à côté du bouton Comparer à l'original. Elle héritait d'Alterner choisi pour une paire, sans moyen d'en sortir.

### Corrigé

- **Un rendu qui ne peut pas tourner est refusé avant la file**, et non en plein milieu : la règle de chaque modèle s'applique aux côtés et aux images du travail avant qu'il entre dans la file, depuis la fenêtre, `silicontrol add`, `grid`, `again`, `vary` comme depuis un autre Mac. Fini : l'édition de H3-Image qui échouait à l'encodeur, la référence de 20 pixels, le prompt de 8 400 jetons, `again` d'une édition dont le fichier de référence a bougé (il dit maintenant de remettre le fichier).
- **Quitter pendant un rendu demande d'abord**, et dit ce qui serait perdu (le rendu, la file, les images non enregistrées, les sujets nommés). ⌘Q, le menu et un `quit` venu d'ailleurs prennent la même décision ; une feuille ouverte ne refuse plus le Quitter en silence.
- **L'accueil pose ses cartes en rangées égales** et défile quand la fenêtre est basse : avec sept modèles, la dernière rangée ne glissait plus sous le bord.
- `silicontrol` : un nombre nu qui peut être un côté est un carré (`2048 11`, c'est 2048², graine 11) ; `reuse` d'un PNG sans références laisse les images de l'édition d'avant ; `{a|a}` est refusé au lieu de mettre deux fois le même travail en file ; `save x.gif` est refusé au lieu de créer un dossier ; les erreurs du moteur sont dites dans la langue de l'app ; `snapshot` capture la vraie fenêtre (avec l'autorisation d'enregistrer l'écran) ou refuse, jamais une image vide.
- La fenêtre Machine construit sa ligne du temps une fois par rendu, et dit « Neural Engine » sous le pointeur.
- Le français prend ses espaces françaises : insécable avant les deux-points, fine avant ; ? ! et dans les « ».

### Pas encore : la Standard sous le Neural Engine

La 0.33 disait que la règle qui fait calculer la Standard en f16 sous le Neural Engine reviendrait sur la table pour la 0.34. Elle y est revenue, deux nuits : la récriture n'est pas prête, et rien n'en sort. Les cinq modèles de la 0.33 rendent exactement comme en 0.33, à ses temps ([Chiffres](ENGINE.fr.md#les-chiffres)) ; Neural Engine éteint, la Standard rend toujours en bf16 au GPU.

### Rendre sur un autre Mac

- Les deux Mac en 0.34.

## 0.33 · Rhossili

Ouah, vous êtes nombreux à utiliser Siliconed, et j'en suis le premier surpris. Désolé de vous infliger autant de changements au fond du moteur, version après version : j'explore Core AI comme un petit fou. En même temps, c'est un logiciel open source en 0.x : on assume !

Toujours sur le sable de Rhossili, où la marée refait la plage deux fois par jour : la 0.33 ne s'arrête plus au deuxième rendu sur les Mac de 16 Go, compile les fonctions de Core AI avant que vous rendiez plutôt que pendant le rendu, finit plus tôt le premier rendu d'un Mac, et montre la machine au travail dans une fenêtre à elle.

### Corrigé

- **Le deuxième rendu n'arrête plus le moteur sur les Mac de 16 Go.** La 0.32 pouvait mourir au deuxième rendu de Krea 2 et de Qwen-Image-2.1 en Compacte sur un M1 Pro de 16 Go, et une fois au Mac mini : deux fils attendaient en même temps sur le flux de Core AI. Le flux n'est plus touché que par un fil à la fois.

### Plus rapide

- **Core AI compile avant que vous rendiez.** Dès que le formulaire reste une seconde et demie sur un modèle et une taille, le moteur compile au fond ce dont ce rendu aura besoin ; après une mise à jour de l'app ou de macOS, chaque modèle installé est compilé au lancement pour le 1024², sur batterie aussi. Un premier rendu n'attend plus Core AI : le premier rendu d'Anima Standard en 1024² au Mac mini, 19,1 → 12,5 s (8,8 s à chaud). La lumière de Core AI, au pied de la colonne, dit quand il compile.
- **Le premier rendu d'un Mac ne chronomètre plus le GPU seul là où il ne peut pas gagner.** Chaque Mac mesure une fois de combien son GPU va plus vite seul qu'à côté du Neural Engine, et le GPU seul n'est essayé que là où ça pourrait payer : au M1 Pro de 16 Go, Z-Image ne l'essaie jamais. Il y prenait deux des huit pas d'un rendu, chacun 90 % plus lent : Z-Image Compacte en 1024² au M1 Pro, les huit pas d'un premier rendu à une taille neuve 84,0 → 68,1 s, ceux du tout premier rendu du Mac 89,6 → 73,6 s.
- **Le décodeur rend à ses plus larges bandes dès la première image d'un Mac** : la préparation lit une fois ce que ses bandes tiennent sur ce Mac, là où le premier rendu se rabattait sur les plus fines. Le premier rendu de Z-Image Compacte au Mac mini sous une limite mémoire de 10 Go, 24,2 → 21,0 s.
- **La part du Neural Engine est suivie à chaque pas**, sur une courbe de ce que coûte chaque part, et se déplace là où le gain paie sur les pas qui restent.
- **Le Neural Engine part plus tôt dans chaque pas** : le travail du GPU qui mène à lui se fait en deux appels, et les rangées du premier passent au Neural Engine dès qu'elles sont prêtes. Qwen-Image-2.1 Compacte en 1024² au M1 Pro, 5,2 % plus rapide le pas.
- **Anima Compacte partage chaque bloc avec le Neural Engine** : 3,6 % plus rapide le pas au M1 Pro, et 4,9 → 4,5 Go de mémoire au plus.
- **Moins de temps entre les étages** : le DiT s'ouvre pendant que l'encodeur de texte tourne et le décodeur à côté du dernier pas, là où la limite mémoire tient les deux ; la fermeture d'un étage n'attend plus rien. Hors du calcul, environ 2,6 s de moins pour Qwen-Image-2.1 Compacte au M1 Pro et 1,8 s de moins pour Anima Compacte ; Qwen-Image-2.1 Compacte au Mac mini, 1,63 → 0,63 s.
- **Temps** au Mac mini M5 Pro, 1024², 8 pas, le modèle chargé, en Compacte : Z-Image 16,2 → 16,3 s, Anima 8,2 → 8,5, Krea 2 27,8 → 27,8, MOSS-Image 18,1 → 18,0, Qwen-Image-2.1 21,0 → 21,6. Au M1 Pro de 16 Go, en Compacte, enfin remesuré : Z-Image 74,3 → 72,0 s, Anima 37,2 → 35,0, MOSS-Image 84,4 → 74,0, et Krea 2 118,1 s et Qwen-Image-2.1 87,8 s là où la 0.32 s'arrêtait au deuxième rendu ([Chiffres](ENGINE.fr.md#les-chiffres)).

### Plus lent, et on le dit : la Standard sous le Neural Engine

- **Neural Engine allumé, la Standard calcule désormais en f16 de bout en bout**, ses fonctions partagées par le GPU et le Neural Engine, là où la 0.32 pouvait encore garder le bf16 au GPU seul quand il allait plus vite. Au Mac mini, la Standard : Z-Image 21,7 → 23,8 s, Anima 7,7 → 8,6, Qwen-Image-2.1 29,4 → 31,2, Krea 2 41,1 → 41,9, MOSS-Image 21,7 → 22,1. Pour Anima Standard, le Neural Engine éteint (Réglages › Général) la rend en bf16 au GPU : 0,84 s le pas contre 0,95. La règle repasse sur la table pour la 0.34.

### L'app

- **La fenêtre Machine** (⌥⌘U, Fenêtre › Machine, ou un clic sur la lumière de Core AI) : le Mac (son modèle, sa puce, sa mémoire et son macOS) et ce que Siliconed peut en tenir ; Core AI, ce qui compile maintenant et ensuite, ce qui est compilé pour ce Mac, son poids et Effacer… ; et le rendu sur un seul axe du temps, sa mémoire (le socle, les poids du modèle, les intermédiaires, sous la limite de Siliconed) et son calcul en TFLOP/s : celui de l'encodeur de texte, celui de chaque pas du DiT avec le Neural Engine et le GPU à part, et celui du VAE.
- **La lumière de Core AI** au pied de la colonne, face à Générer : allumée pendant que Core AI compile, le mot « compile » se remplissant au fil d'une préparation. Les lignes de la préparation dans le rack et à l'accueil sont parties.
- **Debug live** (dans la fenêtre Machine, ou `silicontrol set debug-live on`) : la trace d'un rendu par le moteur, le temps occupé de chaque unité et où elle a attendu, lue par `silicontrol trace`. Éteint à chaque lancement ; aucun coût mesurable (+0,05 % le pas).
- **L'inspecteur de la chaîne** garde les étages, la file, la dernière image et la session, et la barre de la part du Neural Engine.
- **`silicontrol status`** dit `preparing` (ce que Core AI compile, n sur N, les modèles après lui) et le dernier pas (`cycle` : les rangées du Neural Engine, les secondes, les TFLOP/s) ; `calibrating` est parti.
- **Rendre sur un autre Mac** : les deux Mac en 0.33.

## 0.32 · Rhossili

Toujours sur le sable de Rhossili : la 0.32 rend le rédacteur de l'Atelier de prompts aux Mac de 16 Go, rend les fine-tunes que Civitai publie en fp8 et en fp16, et finit plus tôt le premier rendu d'un modèle sur un Mac.

### Corrigé

- **Réécrire et Décrire écrivaient « !!!! » en Compacte** (issue 19), donc sur les Mac qui font tourner le rédacteur en Compacte, ceux de 16 Go d'abord : sa dernière couche perdait ses échelles quand elle tenait en un morceau, et chaque mot sortait comme le premier du vocabulaire. Corrigé, et un mot s'écrit un peu plus vite (94,4 → 90,4 ms au Mac mini M5 Pro).
- **Sur un Mac qui n'avait encore rien mesuré, le décodeur d'Anima et de Krea 2 restait à ses bandes les plus fines**, rendu après rendu : 2,6 s un décodage en 1024² là où ses plus larges bandes en prennent une fraction. Anima Standard en 1024² sur un Mac mini neuf : 9,5 → 7,7 s dès le deuxième rendu.
- **L'image ne bouge plus dans le canevas pendant un rendu** : la barre sous elle (la progression, puis les actions de l'image) se pose sur son pied, et change de hauteur sans la pousser.
- **Un téléchargement interrompu dit ce qu'il va vraiment reprendre** : les morceaux déjà entiers sont gardés, et la fenêtre Modèles (et `siliconed library install`) donne à part ce qui reste à télécharger et la place que le disque doit encore donner.

### Vos modèles

- **Les fine-tunes en fp16 et en fp8 « scaled » de ComfyUI se rendent**, lus comme le bf16 qu'ils contiennent (un poids fp8, ce sont ses codes fois son unique échelle) ; un fine-tune int8 dont les petits tenseurs sont en fp16 se rend aussi. Un fp8 à une échelle par rangée reste refusé, par son nom.
- **Le premier rendu d'un fp8 ou d'un fp16 importé est aussi rapide que celui d'un bf16** : un Krea 2 en fp8, 1024², 8 pas au Mac mini, 212 → 45 s, les mêmes vitesses au bit près.
- **Un modèle plus profond que sa famille est refusé par son nom** à l'import, au lieu de rendre une image fausse sur ses premières couches : « Fn-Moment-Anima-29B-V5.safetensors a 40 couches là où Anima Turbo en a 28 : pas encore pris en charge, bientôt. » (`import_deeper_model`).

### Plus rapide

- **Un modèle jamais rendu sur ce Mac part de la part du Neural Engine que ce Mac a gardée pour les autres**, là où il partait de la moitié : le premier rendu de Krea 2 Standard en 1024² au Mac mini, 45,3 → 39,7 s.
- **La Compacte chronomètre le GPU seul dans son premier rendu**, si bien que le deuxième rendu ne l'essaie plus : il rend dès le départ par la voie la plus rapide. Un choix entre deux voies ne change que pour 3 % ou plus, plus tour à tour au gré du bruit.
- **Temps** au Mac mini M5 Pro, 1024², 8 pas, le modèle chargé. La Compacte : Z-Image 18,3 → 16,2 s, Anima 9,1 → 8,2, Krea 2 30,5 → 27,8, MOSS-Image 19,7 → 18,1, Qwen-Image-2.1 24,0 → 21,0. La Standard : Z-Image 23,1 → 21,7 s, Anima 7,9 → 7,7, MOSS-Image 23,0 → 21,7, Qwen-Image-2.1 32,4 → 29,4, et Krea 2 39,6 → 41,1, plus lent, pas encore expliqué. Ceux du M1 Pro de 16 Go restent ceux de la 0.30 ([Chiffres](ENGINE.fr.md#les-chiffres)).

### L'app

- **« Compilation Core AI… »** remplace « Préparation pour ce Mac, une fois… » pendant que Core AI compile les fonctions d'un modèle, et l'inspecteur Chaîne en donne le temps. Sous le DiT, l'inspecteur montre chaque pas d'un premier rendu : la part du Neural Engine, ses secondes, celles du Neural Engine et du GPU, les pas d'essai marqués, puis la part gardée. `silicontrol status` dit `calibrating` pendant ce temps.
- **Une image de départ se rend sur un autre Mac** : la fenêtre propose l'image de départ, Rendre à nouveau et les variations sur un Mac suivi comme sur le sien.
- **Présentation › Zoom avant, Zoom arrière, Taille ajustée en ligne de commande** : `silicontrol zoom in|out|fit`, le geste du menu, sur l'image ou les cases d'une série.
- **Rendre sur un autre Mac** : les deux Mac en 0.32.

## 0.31 · Rhossili

Toujours sur le sable de Rhossili : la 0.31, c'est le moteur de la 0.30 rendu plus rapide, la Compact d'abord, et tenu de plus près sous sa limite de mémoire.

**Depuis la 0.30, téléchargez la 0.31 sur le [site](https://gwenn-ha-dev.github.io/Siliconed/).** La 0.30 ne vous la signale pas : sur certains Mac, son panneau « nouvelle version » fermait l’app au lancement, et la 0.30 ne voit donc plus aucune nouvelle version. La 0.31 corrige le panneau, et à partir d’elle l’app lit de nouveau chaque version publiée.

### Plus rapide

- **La Compact calcule en int8 × int8 au GPU.** Le produit entier de Core AI multiplie désormais les codes publiés de la Compact par l’activation ramenée en int8 rangée par rangée, la recette de sa référence int8 ; les rangées du Neural Engine gardent leur W8A16, sur une copie des codes rangée pour lui. Un pas du DiT à 1024² sur le Mac mini M5 Pro va de 10 à 40 % plus vite qu’en 0.30, pour les cinq modèles. La Compact achète désormais du temps autant que de la mémoire, là où la 0.30 disait qu’elle n’achetait que de la mémoire ([Les chiffres](ENGINE.fr.md#les-chiffres)).
- **Le décodeur garde le GPU occupé** : ses bandes tournent à deux appels en vol au lieu d’un à la fois, pendant que le CPU prépare le suivant. Le VAE à 1024² sur le Mac mini : Z-Image 1,25 → 0,89 s, Qwen-Image-2.1 1,67 → 1,26 s, Anima et Krea 2 0,77 → 0,48 s, MOSS-Image 1,32 → 0,92 s, les mêmes pixels au bit près.
- **Une taille jamais rendue décode à pleine allure dès la première image** : ses bandes se dimensionnent d’après ce que les autres tailles ont tenu sur ce Mac, là où la 0.30 retombait sur les bandes les plus fines (4,5 à 8 s de VAE à une taille neuve).
- **Le Neural Engine n’est gardé que là où il aide** : le moteur chronomètre aussi chaque modèle au GPU seul et garde le plus rapide. Sur le Mac mini, Anima et Krea 2 rendent désormais au GPU seul. Les premiers rendus d’un modèle à une taille neuve essaient chacun une façon avant que la plus rapide soit gardée.
- **Les temps** au Mac mini M5 Pro, 1024², 8 pas, le modèle chargé. La Compact : Z-Image 23,8 → 18,3 s, Anima 10,2 → 9,1, Krea 2 46,9 → 30,5, MOSS-Image 24,7 → 19,7, Qwen-Image-2.1 32,2 → 24,0. La Standard : Z-Image 23,8 → 23,1 s, Anima 7,9 → 7,9, Krea 2 43,2 → 39,6, MOSS-Image 25,7 → 23,0, et Qwen-Image-2.1 29,7 → 32,4, plus lente. Ceux du M1 Pro de 16 Go sont encore ceux de la 0.30 ([Les chiffres](ENGINE.fr.md#les-chiffres)).

### La limite de mémoire, tenue de plus près

- **Jamais au-delà de la limite à une hauteur jamais lue.** En 0.30, les appels du DiT à une hauteur que le Mac n’avait pas encore mesurée s’estimaient en mettant une autre hauteur à l’échelle de ses rangées, ce qui pouvait tomber court (jusqu’à 650 Mo au Mac mini) ; les bandes plus fines d’un décodeur aussi. Les deux sont désormais bornées d’après ce que tiennent les fonctions, jamais sous une mesure.
- **La limite tient d’un rendu au suivant.** La mémoire que macOS compte encore après sa libération est rendue avant que chaque étage se planifie : le troisième rendu d’une session se planifie comme le premier.
- **Le décodeur est jugé avant le DiT** : un décodage qui ne peut pas tenir est refusé avant les minutes du DiT, plus après. Si un décodage est arrêté malgré tout, le résultat du DiT est gardé et décodé une fois de plus, sans relancer le DiT.
- **Une image plus grande se juge d’après les plus petites.** À une taille plus grande que toutes celles que ce Mac a rendues, ce que chaque étage tiendra se prévoit d’après celles qu’il a rendues, et un rendu qui ne peut pas tenir est refusé d’emblée, avec le chiffre qui manque. À une taille sans rien pour en juger, le rendu part sous la veille de la limite.
- **Une forme qui s’est un jour arrêtée à la limite est réessayée sous une limite plus grande** : relever la limite de mémoire dans les Réglages la laisse tourner de nouveau, là où la 0.30 ne la reprenait jamais.
- **Une mise à jour garde ce que ce Mac a appris** de la mémoire d’un étage, tant que l’étage calcule de la même façon.

### Corrigé

- **Sous le Neural Engine, le premier pas d’un rendu était un peu faux** (2,8 % du GPU seul) : un tampon était lu avant que le GPU l’ait écrit. Corrigé.
- **Un fine-tune de MOSS-Image dont le fichier nomme ses tenseurs sous un préfixe** s’importait puis ne se rendait pas ; il se rend désormais, comme ceux des quatre autres modèles.
- **Un Qwen-Image-2.1 qui ne rend que des images noires ou cassées après une mise à jour depuis la 0.21** (issue 17) : les fichiers que partagent les versions d’un modèle (tokenizers, VAE) sont désormais vérifiés une fois contre leurs octets publiés ; un fichier abîmé est retiré et retéléchargé seul.
- **Un rendu qui tourne mal dit où** : un résultat non fini rougit la boîte du DiT, plus celle du VAE, et n’est jamais décodé ; une image perdue parmi plusieurs graines est dite, par sa graine et son étage, les autres gardées, et la progression va quand même jusqu’au bout.
- **Krea 2 relit les LoRA aux noms de diffusers** (issue 17), y compris celles qui adaptent le pas de temps et la dernière couche : la LoRA de distillation en 4 pas que la 0.21 appliquait et que la 0.30 refusait se rend de nouveau.
- **Un long prompt collé ne déborde plus sous sa boîte** (issue 18), barres de défilement toujours affichées.
- **Reprendre ces réglages et Rendre à nouveau ramènent les images d’édition de l’image elle-même**, et aucune pour une image faite du bruit, au lieu de garder celles de l’Atelier de prompts.
- La grille d’une série suit la fenêtre quand elle rétrécit comme quand elle grandit ; les Réglages ne laissent plus la moitié de leur fenêtre vide sous l’Atelier de prompts ; les vignettes d’images de l’Atelier se rangent côte à côte ; le nom de l’édition reste lisible sur un ciel pâle ; une grille garde le nom d’une LoRA après que le rack a changé de modèle ; le panneau Chaîne détaché garde sa taille minimale.

### L’app

- **L’interrupteur Neural Engine remplace Précision** (Réglages › Général), allumé par défaut : il n’a jamais choisi une précision, seulement si le moteur peut se servir du Neural Engine. L’Exacte de la 0.30 devient l’interrupteur éteint. `silicontrol set neural-engine on|off` ; `siliconed check --neural-engine off|on|RANGÉES`.
- **La graine : une case Fixe à côté du champ et du dé.** Décochée, le champ montre en grisé la graine que le dernier rendu a tirée, sélectionnable pour la copier, et « — » avant le premier ; cocher Fixe la garde. La bulle des Graines dit lesquelles elle rend (3 graines : 9402 à 9404).
- **⌘0 rend les cases d’une série à la fenêtre** après qu’on les a dimensionnées à la main.
- **Chaque bouton grisé dit pourquoi** quand le pointeur s’y pose.
- **L’image disque** s’ouvre sur un fond à elle.
- **`silicontrol`** : un `--drapeau` qu’une commande ne prend pas est refusé par son nom, où qu’il soit, et un prompt qui commence par `--` se place après un `--` seul ; `add` et `grid` remplissent le rack comme un clic, sans la série qu’il tenait avant, `grid` avec la graine qu’il a tirée ; `measure` dit l’interrupteur Neural Engine et la limite de mémoire (deux colonnes de plus à son TSV) ; `set precision` s’en va, pour `set neural-engine`.
- **Des temps de votre Mac** : un formulaire d’issue prend ce qu’imprime `silicontrol measure`, les Mac de 8 Go d’abord ([le formulaire](https://github.com/gwenn-ha-dev/Siliconed/issues/new?template=times.yml)).
- **Rendre sur un autre Mac** : les deux Mac en 0.31.

## 0.30 · Rhossili

La première édition qui porte un nom de plage : Rhossili, cinq kilomètres de sable au bout de la péninsule de Gower, au pays de Galles. Chaque édition aura la sienne, quelque part sur la côte atlantique entre l’Irlande et la Galice ; le nom s’affiche à droite de la barre de la fenêtre et dans « À propos ». De la 0.21 à la 0.30, le saut dit la rupture : un moteur neuf, et une fenêtre neuve.

### Core AI

Siliconed portait ses propres noyaux Metal, réglés puce par puce et mesurés sur chaque Mac avant son premier rendu. Depuis la 0.30, il calcule sur **Core AI**, le runtime qu’Apple livre avec macOS 27 : Apple écrit et règle les noyaux pour chaque puce, le GPU comme le Neural Engine, et Siliconed garde ce qui est à lui — les modèles, leur mémoire, leur preuve. **macOS 27 est requis** ; sur macOS 26, la 0.21 reste la dernière version.

- **Les noyaux d’Apple, sur chaque puce.** Chaque modèle est quelques fonctions Core AI écrites en Swift et la boucle qui les appelle : aucun noyau à nous à entretenir, aucune table de puces, rien à mesurer avant le premier rendu. Un Mac neuf, un macOS neuf, et Core AI apporte ce qui leur va ([Le moteur](ENGINE.fr.md#core-ai)).
- **Le Neural Engine travaille sur tous les modèles.** Sa part de chaque bloc se trouve pendant le rendu, pas après pas, et passe à l’unité qui finit la première ; le rendu suivant repart d’où le dernier s’est arrêté. La Standard peut s’en servir aussi, ses poids bf16 arrondis une fois en f16 ; le moteur chronomètre une fois les deux façons sur ce Mac et garde la plus rapide. Précision › Exacte garde le GPU seul, dans l’arithmétique propre du modèle.
- **Les fichiers publiés, tels quels** : les bf16 de l’éditeur pour la Standard, des int8 publiés pour la Compact, déquantifiés dans les fonctions de Core AI. Une installation est un téléchargement, sans préparation après lui, et les deux versions d’un modèle vivent côte à côte.
- **Sous la limite de mémoire, dès le premier rendu.** Chaque étage se planifie à l’octet avant toute allocation ; un modèle plus gros que la limite garde les poids qui tiennent et lit les autres du disque pendant qu’il calcule ; ce que Core AI tient pour ses fonctions se lit en vol, chaque milliseconde ; une grande image se décode par bandes ; ce qui ne peut pas tenir est refusé d’emblée. La limite (¾ de la mémoire du Mac moins 2 Go par défaut) se règle de 4 Go à la mémoire moins 4 Go, dans Réglages › Mac ([La mémoire](ENGINE.fr.md#la-mémoire-et-le-budget)).
- **Les LoRA calculées à côté du produit qu’elles adaptent**, jamais fondues dans les poids, sur les deux versions : fondue, la petite retouche d’une LoRA se perdait dans les codes int8, et en partie en bf16.
- **Compilé une fois.** Core AI compile une fonction pour ses formes : le premier rendu à une taille neuve, dans une version pas encore lancée ou avec une LoRA d’un rang neuf compile d’abord, et la Chaîne le dit (« Préparation pour ce Mac, une fois… »). Chaque rendu suivant démarre aussitôt. Réglages › Mac pèse ce qui a été compilé et l’efface (« Compilé pour ce Mac ») ; une mise à jour de l’app l’efface d’elle-même.
- **Vérifié dans l’arithmétique des poids** : la Standard contre diffusers et transformers en bf16, la Compact contre les produits int8 de ComfyUI, la mémoire de chaque session contre son plan ([VERIFY.fr.md](VERIFY.fr.md)).
- **Les bits appartiennent au système** : une même graine redonne la même image à l’œil, plus forcément le même fichier à l’octet près d’un macOS à l’autre.
- **Les temps** : [Les chiffres](ENGINE.fr.md#les-chiffres). Sur le Mac mini M5 Pro, la Standard va aussi vite qu’en 0.21 ou plus vite ; la Compact est plus lente (1,1 à 1,5 ×) : les noyaux int8 de la 0.21 étaient les nôtres, et sur un GPU qui calcule le bf16 aussi vite que le f16, la Compact achète désormais de la mémoire, pas du temps.

### L’app

- **Une nouvelle fenêtre, en trois plans.** L’image est le fond de la fenêtre, d’un bord à l’autre. À gauche, une seule colonne, la chaîne de l’idée au bouton : les boîtes Texte et Images (l’Atelier de prompts), les encodeurs, le DiT et ses réglages, le VAE, et Générer épinglé à son pied ; elle se replie (⌥⌘R, ou le bouton de la barre d’outils) et son bord se tire. À droite, le temps : la file en tuiles fantômes au-dessus du rendu en cours, puis l’historique, qui s’élargit en grille par-dessus l’image (⌥⌘G) ([La fenêtre](APP.fr.md#la-fenêtre)).
- **Le verre** : les deux colonnes sont en verre au-dessus de l’image. Ajustée, l’image tient entière dans la place qu’elles laissent ; zoomée, elle glisse sous elles jusqu’aux bords de la fenêtre, et le rideau et la grille d’une série de même. Réglages › Général › Fenêtre › Verre les rend opaques.
- **La chaîne se détache** dans une fenêtre flottante à elle (le deuxième bouton de la barre d’outils) ; la fermer la ramène à sa place.
- **Le panneau Chaîne dessine la mémoire du rendu dans le temps** : une courbe sur tout le rendu, la limite de mémoire en travers, une marque où chaque étage commence, ses poids gardés au survol ; un rendu sur un autre Mac arrive avec sa courbe aussi. Les détails de l’image (⌘I) sont un popover du ⓘ sous l’image, chaque étage avec son temps, sa mémoire et son unité ; l’inspecteur Chaîne (⌥⌘I) donne une ligne par étage, avec les parts du GPU et du Neural Engine de son arithmétique.
- **Importer un modèle ou une LoRA** : par le menu, le bouton « Importer… » de la fenêtre Modèles ou en déposant un `.safetensors` sur la fenêtre. Le fichier est reconnu à ses tenseurs, copié tel quel et lu dans le format de son auteur ; un modèle de base non distillé est refusé, et l’app dit pourquoi. Depuis un Mac qui calcule sur un autre, le fichier est envoyé à celui-ci (`silicontrol import`).
- **Les LoRA montrent leurs mots clefs** quand le fichier les donne : sous la LoRA, un clic les met dans le prompt.
- **L’Atelier de prompts n’a plus rien à télécharger** : le rédacteur est l’encodeur de Qwen-Image-2.1 tel qu’il est publié. Quand la Standard ne tient pas dans la limite de mémoire, l’app propose la Compact pour écrire sur ce Mac.
- **Le Détail sur les cinq modèles** : Anima, Krea 2 et MOSS-Image offrent à leur tour « Détail : Normal · Plus · Maximum », chacun au réglage trouvé pour lui.
- **MOSS-Image lit les longs prompts**, jusqu’à 1 024 jetons comme les autres, et part d’une image lui aussi.
- **Précision remplace l’interrupteur Accélérateurs** (Réglages › Général) : Exacte garde le GPU seul, dans l’arithmétique propre du modèle ; ANE, le défaut, laisse le Neural Engine prendre le travail qu’il fait plus vite sur ce Mac.
- **L’historique en grille sélectionne au lasso**, et sa tête exporte, copie ou retire la sélection. Toutes les séries de la session se gardent : leurs cases sont des images ordinaires de l’historique, sous une tuile de série qui se replie. La planche est un export (Exporter la planche…, Copier la planche), et Graines est lui aussi une série, ses cases toujours rendues en une passe.
- **Le zoom se borne en pixels de l’image** : jusqu’à 16 points par pixel, dessinés en carrés au-delà d’un point par pixel.
- **Espace écarte les composants** (Image › Écarter les composants, ⌥⌘F) : les colonnes et la barre sous l’image s’en vont ; Espace ou Échap les ramènent.
- **Une nouvelle version se dit au lancement** : l’app demande à GitHub le dernier numéro, et une version plus récente s’affiche dans un petit panneau, avec un bouton qui télécharge son image disque. Réglages › Général › Mises à jour l’éteint.
- **Les téléchargements ne portent aucun jeton** : tous les dépôts que l’app lit sont ouverts. Un dépôt à accès restreint lié depuis Hugging Face ne propose aucun fichier ; sa fiche dit de le télécharger depuis sa page et de l’importer.
- La fenêtre fait au moins 1140 × 680.
- **`silicontrol`** : `set glass [on|off]` ; `set updates [on|off]` ; `set memory` ; `compiled [erase]` ; `sheet g2 <fichier|dossier>` ; `grid --wait --out D` y écrit la planche (`--no-sheet` s’en passe) ; `rack fold|unfold|top|dit|detach|dock` ; `remove g2` et `reuse g2` ; `uninstall legacy` ; `set preview [on|off]`. `siliconed uninstall` n’agit qu’avec `--yes`.

### Ce qui part

- **Les versions Légères** (4 bits) et la lecture des GGUF : le lien « Ouvrir dans Siliconed » d’une page Hugging Face ne propose plus que des fichiers `.safetensors`.
- **Le Rendu plus rapide** (Bêta) : chaque évaluation se fait en pleine taille, la recette vérifiée contre la référence.
- **« Mesurer ce Mac… »**, la carte des capacités et le rapport de diagnostic : Core AI choisit pour la puce, et ce dont le moteur a besoin, il le lit pendant le rendu.
- **La fenêtre à part de l’Atelier de prompts**, et son pli (⌥⌘L) : une seule colonne de l’idée au bouton désormais. `silicontrol lab open|close|detach|attach` partent avec elle.
- **Le plein écran**, remplacé par Espace ; **les Statistiques** et la bulle des détails, remplacées par l’inspecteur Chaîne et les détails de l’image ; **Ajouter la planche à l’historique**, remplacé par l’export.
- **L’ancienne bibliothèque n’est pas reprise** : les modèles se réinstallent depuis l’app, et la fenêtre Modèles propose de libérer la place que tenaient les fichiers de la 0.21 (**Libérer…**).

## 0.21

### Plus rapide sur les grands Mac

- **Le débruiteur tourne en un seul flux de travail GPU**, pour les cinq modèles : le travail d'un bloc part sur le GPU sans attente entre les opérations, les rangées du Neural Engine à côté, et là où le budget mémoire tient les poids du modèle, ils sont lus sur place au lieu d'être relus en flux. La carte des capacités mesure ce couple comme un rendu le fait tourner. Les temps sur la machine de référence : [Les chiffres](ENGINE.fr.md#les-chiffres).
- **Les Compact calculent en int8 × int8 (W8A8)** sur les unités tensorielles du GPU là où la mesure de ce Mac les trouve plus rapides, comme leurs éditeurs les calculent : l'activation tournée et quantifiée en int8 par ligne par l'opération qui la produit, les poids lus sur place. Contrôlé contre la recette de ComfyUI sur les entiers publiés (`siliconed check <modèle> dit --variant compact --int8-activations`).
- **Les décodeurs tournent en bf16** là où la carte les trouve plus rapides, et la fin de chaque phase n'attend plus que ce que Metal tient encore.

### L'app

- **Un ✕ sur les vignettes de l'historique** : au survol, un clic sur le ✕ retire l'image de l'historique ; ⌘Z la rend.
- **L'atelier dans une fenêtre à lui** : un bouton dans son en-tête détache la plaque dépliée dans une fenêtre aussi grande qu'on la veut, son texte grandissant avec elle ; fermer la fenêtre replie l'atelier sur sa ligne sous l'image (`silicontrol lab detach`, `lab attach`).
- **Choisir les pas**, une option Bêta (Réglages › Avancé › Bêta), éteinte par défaut : allumée, la boîte du débruiteur propose le nombre de pas, pour une LoRA distillée en moins de pas (Krea 2 en 4) ; éteinte, chaque rendu reprend le nombre du modèle.
- **L'atelier s'ouvre replié tant qu'aucun modèle n'est installé**, pour laisser voir les modèles à télécharger ; il se déplie quand le premier est prêt.
- **Après la mise à jour**, un modèle dont les poids changent dans la 0.21 (les Compact de Z-Image et d'Anima, toutes les Légères) ne rend plus avant de les prendre : l'accueil dit lesquels, avec la version choisie, et propose **Mettre à jour…** ; la fenêtre Modèles aussi, quand un autre modèle est prêt.

### Les Légères, dans notre propre 4 bits

- **Les Légères de Z-Image, de Qwen-Image-2.1, d'Anima et de Krea 2 passent à notre propre 4 bits (SQ)**, à la place des GGUF Q4_K_M de tiers : plus fidèles au modèle de l'éditeur que le Q4_K_M qu'elles remplacent, à peu près à la vitesse de la Compact et avec moins de mémoire. Un fichier par famille, publié sur Hugging Face (`gwenn-ha-dev/…-Siliconed-SQ4`). Une Légère installée prend ses nouveaux poids à sa prochaine installation, qui retire les anciens (le modèle d'image pèse 5,0 Go pour Z-Image, 4,4 Go pour Qwen-Image-2.1, 1,7 Go pour Anima, 7,6 Go pour Krea 2).

### Les Compact de Z-Image et d'Anima

- **Les Compact de Z-Image et d'Anima passent en int8 convrot**, comme celle de Qwen-Image-2.1 : le modèle d'image de Z-Image vient de Comfy-Org, celui d'Anima de Bedovyy, à la place des GGUF Q8_0 d'unsloth et de vanes430. Leurs encodeurs de texte ne changent pas, et les deux sont contrôlées contre diffusers (`siliconed check`). Une Compact installée prend son nouveau modèle d'image à sa prochaine installation (6,2 Go pour Z-Image, 2,6 Go pour Anima), qui retire l'ancien.

## 0.20

### L'Atelier de prompts, sous l'image

- **L'Atelier de prompts est une barre sous l'image** au lieu d'une fenêtre à part. Replié, c'est une ligne : les images qui partent, le texte, ✦ Réécrire, le temps que prendra le rendu et **Générer**. Déplié (un clic sur le texte, Présentation › Afficher l’Atelier de prompts ou ⌥⌘L ; Échap le replie), c'est une plaque de verre par-dessus l'image, aux bords qui s'estompent, l'image gardant sa taille ; un clic sur l'image le replie. La fenêtre s'ouvre sur lui déplié. Replié, sa ligne ne lance rien : un clic dessus ne fait que le déplier.
- **Un texte, un jeu d'images** : le texte de l'atelier est le prompt du rack et ses images sont les entrées du rack, chacune avec son rôle. Plus rien à porter : Porter dans le rack et Utiliser le prompt du rack disparaissent. Les sujets que cite le texte (`@alice`) se traduisent à la mise en file ; le PNG garde le texte tapé et ce qu'a lu le modèle.
- **Générer là où l'idée s'écrit** : au bout de la ligne repliée, et au pied de la plaque dépliée avec ce que coûte le rendu (taille, mémoire, rendus, temps). Ce qui empêche Générer s'y dit, avec la plus grande taille que ce Mac rend quand la mémoire manque, comme les images que le rendu ne lira pas.
- **Les rôles** : sous Qwen-Image-2.1 une image prend la place suivante (l'image à éditer, puis les références) ; sous Z-Image, Anima, Krea 2 et MOSS-Image elle arrive sans rôle, avec Décrire et Partir de cette image. Changer de modèle ne donne jamais de rôle et n'en change aucun en un autre : un rôle que le modèle n'a pas reste, sans effet, et resservira au retour sur le modèle qui l'a. La force d'une image de départ se règle sur sa vignette seule.
- **Ce qui est grisé ne part pas** : sous un modèle qui ne lit pas d'image, le `@nom` d'un sujet est grisé dans le texte et retiré de ce que lit le modèle (tout autre `@` reste du texte : les artistes d'Anima) ; sous tout modèle, de même pour un renvoi à une image que le rendu n'emporte pas (`image 3` avec deux images). Le texte tapé les garde, et le pointeur posé dessus dit pourquoi.
- **Décrire et Réécrire** défilent en écrivant et gardent en vue la fin de ce qu'ils ajoutent ; la main reprend le défilement quand elle veut.

### Le rack et l'historique

- **Le rack lit l'atelier** : deux petits ports en lecture en tête, Texte et Images (ou Image de départ), chacun au-dessus de l'encodeur qu'il nourrit, son fil tombant droit ; un clic sur l'un ou l'autre déplie l'atelier. Son pied garde la file, la mesure de ce Mac et ce qui a échoué.
- **La chaîne en petit** : descendu jusqu'aux réglages du débruiteur, une bande en haut du rack montre la chaîne, l'étage qui travaille allumé, le temps de chaque étage dessous ; un clic ramène les boîtes.
- **Les pas** ne paraissent dans la boîte du débruiteur qu'hors de la recette du modèle (réglages d'un PNG repris, `silicontrol add --steps`), avec une ✕ pour revenir aux 8 pour lesquels il est distillé.
- **Les LoRA en cartes** : un seul Ajouter (les LoRA du modèle, puis Importer…), et une carte par LoRA : une case pour l'éteindre sans la perdre, sa force au curseur ou en chiffre tapé, ses mots déclencheurs en bouton qui les met en tête du prompt ; clic droit pour la remplacer, la remettre à 0,8 ou la retirer.
- **L'historique est une colonne à droite** : Envoyer à l'atelier et Éditer avec Qwen-Image-2.1 au menu d'un rendu. Une image déposée sur le canevas va à l'atelier, et Reprendre ces réglages est au menu de sa vignette : un PNG écrit par Siliconed ne change plus le rack de lui-même.
- **Rendre à nouveau (même graine) garde la taille de l'image** : une édition faite à une taille tapée revenait aux proportions de sa première image.

### Les séries, par le bracketing

- **Un ± jaune à droite de tout ce qui peut varier** : la graine (sur la ligne Graine : un lot de trois, ce sont trois graines, s, s+1, s+2), la force d'une LoRA, celle de l'image de départ, le solveur, le Détail, et le texte. Vide, il propose ; plein, il fait varier. Sa bulle (ou Bracketer… au clic droit) tient les valeurs en pastilles, une croix sur chacune, un + et un pas et un nombre qui les refont ; trois valeurs autour de l'actuelle pour commencer (une LoRA à ±0,2, un départ à ±15 points, trois graines). **Comparer des LoRA…** sur la pile des LoRA met une LoRA par case, à côté de l'image sans.
- **Varier ce mot…** sur un mot ou une sélection : le groupe se dessine en pastille dans le texte (« teal · coral red · mustard yellow »), des accolades tapées à la main en deviennent une ; un clic dessus ouvre sa bulle.
- **Générer rend toute la série en images finies**, à leur nombre de pas, chacune dans l'historique dès qu'elle finit ; le canevas montre la grille pendant le rendu et jusqu'à ce qu'on choisisse une image, et **Ajouter la planche à l'historique** en fait une image. Deux axes au plus, colonnes et rangées : une ligne par axe à côté de Générer dit ce qui varie, sa ✕ ramène ce réglage à une valeur, ⇄ échange colonnes et rangées, et le bouton compte ce qu'il rendra (« Générer 9 images »).
- **Les esquisses, Finir cette image et le panneau d'exploration disparaissent** : une série n'est faite que d'images finies. Chaque case est l'image qu'un rendu seul donnerait, contrôlée au bit près (un 3 × 3 de mots et de graines, et un lot de trois graines, contre les mêmes rendus faits un par un).

### Vos consignes au rédacteur

- **Réglages › Atelier de prompts montre les dix consignes** que suit le rédacteur (Réécrire et Décrire, pour chacun des cinq modèles), entières, en anglais, telles qu'elles partent. Modifiez-en une et la vôtre part à la place de la nôtre, pour ce modèle et ce geste seulement ; Rétablir ramène la nôtre ; une consigne laissée telle quelle suit la nôtre d'une version à l'autre. La barre de l'atelier dit « Votre consigne » à côté du nom du modèle, et un clic dessus l'ouvre.

### La charte de l'icône, et les Réglages

- **La fenêtre prend les couleurs de l'icône** : la nuit un indigo, avec une lueur menthe pour ce qui tourne ; le jour une nacre à l'encre indigo ; les fils en pêche, rose et ciel à clarté égale, une série en jaune, un refus en rouge. Le bleu du système quitte la fenêtre : segments, cases et liens dans l'indigo de la charte, le curseur en pêche et la sélection en indigo léger dans le prompt et dans les consignes au rédacteur.
- **Les Réglages redessinés** : des onglets à icône, Général · Mac · Atelier de prompts · Avancé, une rangée par réglage avec son nom, une ligne, et la phrase entière au survol. Mac tient ce Mac — sa puce, sa mémoire, sa mesure en quelques mots — et les Mac qu'il emprunte ; Général dit où est la bibliothèque, ce qu'elle pèse et ce qui reste sur son disque.

### La mesure de ce Mac

- **Sa feuille demande un Mac au repos** à côté de Lancer, quand vous l'ouvrez vous-même ; le premier rendu la lance toujours de lui-même, comme la ligne de commande. Une mesure finie s'applique même quand les réglages ont été lus avant elle.
- **Elle dit mieux sa propre durée** : les tuiles des produits minces se choisissent en deux tours au lieu de trois (les mêmes plans sur les cartes de trois Mac), et le temps qu'elle annonce compte désormais ses essais de tuiles et ses contrôles d'un Mac occupé. Les cartes prenaient 1,7 à 2,1 fois ce qu'elles annonçaient ; un Mac assez lent pour passer le plafond de cinq minutes se mesure désormais à un palier plus léger.

### Les bibliothèques faites de liens

- **Une bibliothèque dont le stock, les cartes ou les composants sont des liens symboliques** se pèse à travers eux (un dossier lié ne pesait rien), se déplace avec les fichiers qu'ils atteignent (un déplacement n'en emportait aucun, puis retirait les liens de l'ancienne place) et se copie dans la copie de travail. Retirer quoi que ce soit retire toujours le lien, jamais sa cible.

### silicontrol

- **`silicontrol lab`** : ce que tient l'atelier, replié ou déplié ; le déplier et le replier, y ajouter une image, lui donner un rôle, l'en retirer ; **`lab rewrite`** et **`lab describe N`** pressent ses boutons, le texte écrit dans le champ avec ses marques. Les LoRA du rack disent si elles sont allumées.
- **`silicontrol settings [general|macs|lab|advanced]`** ouvre les Réglages sur un onglet, et `settings lab rewrite --for ID` sur une consigne ; **`silicontrol instructions`** les lit, les fixe et les rétablit.
- **`silicontrol grid --no-sheet`** rend une grille comme Générer rend une série ; `grid` donne ses axes à la série de la fenêtre. `grid --sketch` et `finish` partent avec les esquisses.

### Contrôles

- **Le DiT d'Anima et sa trajectoire en 8 pas se contrôlent en 1536²** contre diffusers, en pleine précision et sur les chemins en demi-précision (`siliconed check anima`) ; leurs goldens s'écrivent sur demande (`anima.py --size 1536`).

- **La même image qu'en 0.19** pour les mêmes réglages et la même graine, contrôlée au bit près sur un rendu Z-Image, un départ d'image sous Z-Image et une édition Qwen-Image-2.1 avec un sujet et deux images.

## 0.19

### Partir d'une image (img2img)

- **Z-Image, Anima, Krea 2 et MOSS-Image partent d'une image** au lieu du bruit et en gardent la composition : dans l'Atelier de prompts, **Partir de cette image** sur l'une de ses images, puis Porter dans le rack. Jamais par défaut : une image déposée pour être décrite ne fait pas du rendu suivant un img2img. ([#12](https://github.com/gwenn-ha-dev/Siliconed/issues/12), merci à vekakela)
- **Sa force, de Fidèle à Libre** (0 à 100 %, la `strength` de diffusers, telle que le PNG l'écrit), pour commencer 65 % sur Krea 2, 75 % sur Z-Image et Anima, 80 % sur MOSS-Image. La boîte Images du rack montre l'image et sa force, à retoucher entre deux rendus ; le format prend le format recommandé le plus proche de ses proportions, et tout autre garde le centre de l'image. La vignette dit quand la force est si haute que le rendu ne voit plus l'image (à 8 pas, au-delà de 87,5 %).
- **Contrôlé contre diffusers** sur les quatre familles, Standard et Compact (`siliconed check`) ; l'app donne l'image de la ligne de commande, au bit près. `silicontrol start-image` et `add --strength` font de même. Le départ de Qwen-Image-2.1 reste l'image qu'il édite.
- **L'Atelier de prompts changera de forme** dans une prochaine version : ses gestes passent dans la fenêtre principale, à côté de l'image.

### Les accélérateurs, allumés par défaut

- **Un seul interrupteur, Accélérateurs**, dans la boîte du DiT, par modèle, et le choix est gardé : le Neural Engine, et maintenant les unités tensorielles du GPU. **Allumé par défaut sur chaque version, la Standard comprise** (un Neural Engine éteint avant la 0.19 reste éteint). Éteint, le DiT est en fp32 de bout en bout, comme avant. Grisé, avec sa raison, sur un Mac dont la mesure ne leur donne rien à faire, et il le dit avant la première mesure de ce Mac. ([#14](https://github.com/gwenn-ha-dev/Siliconed/issues/14), merci à mrdereksutton)
- **Les unités tensorielles du GPU** : là où la mesure de ce Mac trouve le bf16 plus rapide que le fp32 (c'est le cas du GPU d'un M5, pas de celui d'un M1 Pro), le DiT arrondit une activation en bf16 avant un produit sur un poids bf16 et fait son attention sur des opérandes bf16 ou fp16, les sommes en fp32 ; la carte choisit la tuile de chaque produit. **Sur un tel Mac, l'image de la Standard aux réglages par défaut n'est donc plus celle du fp32** : elle est contrôlée contre diffusers en bf16, son erreur sous celle de la référence plus 25 %, comme l'étaient déjà les produits du Neural Engine. Accélérateurs éteints rendent l'image fp32.
- **La Compact et la Légère aussi** : les poids int8 et Q8_0 publiés prennent leur activation arrondie en bf16, et les poids Q4_K et Q5_K de la Légère sont lus tels que publiés, dépliés une fois en entiers fp16 exacts (exacts à l'accumulation fp32 près, contre fp64). Sur un M5 Pro en 1024², les Compact int8 (Krea 2, Qwen-Image-2.1, MOSS-Image) prennent 18 à 32 % de temps de moins, les Légères 3 à 10 %.
- **Sur un M5 Pro, la Standard en 1024² prend 34 à 72 % de temps de moins qu'en 0.18**, chaque version à ses réglages par défaut (Rendu plus rapide éteint), le prompt du témoin, graine 42 : Z-Image 28,6 s (75,0 en 0.18), Qwen-Image-2.1 32,4 s (89,6), Anima 10,5 s (16,0), MOSS-Image 29,8 s (47,8), Krea 2 53,4 s (189,9) ; pics de 1,6 à 2,1 Gio, aucun swap. Sur un M1 Pro, dont le GPU ne calcule pas le bf16 plus vite que le fp32, l'image de la Standard reste celle du fp32 et l'essentiel de ce gain ne s'applique pas.

### La carte : un seul plan pour deux mesures

- **Mesurer deux fois le même Mac donne le même plan** sur la Standard et sous une LoRA, donc la même image pour une graine ; sur la Compact et la Légère, presque. Les appels courts sont lus de leur côté rapide, une troisième chaîne est mesurée là où deux ne s'accordent pas, le réveil du GPU après un repos est mesuré et compté à chaque auto-attention.
- **Le Neural Engine avant les unités matricielles du CPU** : là où les deux pourraient partager les produits du GPU, le Neural Engine est pris jusqu'à 15 % plus lent — moins de watts, aucun cœur du CPU à pleine charge — et à égalité sous l'erreur de la différence.

### La fenêtre

- **Déplacer une image zoomée en Rideau et Alterner** : zoomé, glisser n'importe où déplace l'image ; la ligne du rideau bouge par sa poignée et les flèches, un clic alterne. Le trackpad ne change pas. ([#10](https://github.com/gwenn-ha-dev/Siliconed/issues/10), merci à switchpants)
- **Atelier de prompts** : une taille minimale de fenêtre, le texte écrit de haut en bas, un bouton pour effacer le prompt dans le rack et l'atelier (⌘Z le ramène) ; le rédacteur s'arrête quand il tombe dans une boucle et n'en garde qu'une occurrence ; celui de Krea 2 et de MOSS-Image décrit ce qui est là au lieu de lister ce qui manque, et étoffe un prompt d'un mot. ([#7](https://github.com/gwenn-ha-dev/Siliconed/issues/7), merci à switchpants)
- **Enregistrer chaque image dans…** dans les Réglages : chaque image dans un dossier de votre choix, éteint par défaut, le PNG et ses métadonnées comme les écrit l'export ; `silicontrol set save-images`. Merci à mrdereksutton, dont le fork avait l'idée, et pour le libellé VoiceOver du menu Variations qui en est repris.
- **Format en deux échelles (Bêta)** : Réglages › Avancé › Bêta peut couper le menu Format en une proportion (1:1, 4:5, 3:4, 2:3, 9:16 et leurs paysages) et une résolution, 1K ou 2K, côtés en multiples de 32 pour chaque modèle ; `silicontrol add` et `grid` lisent les mêmes formats, comme `3:4@2K`. ([#13](https://github.com/gwenn-ha-dev/Siliconed/issues/13), merci à mrdereksutton pour l'idée et le tableau derrière)
- **Le Rendu plus rapide devient une option Bêta**, éteinte par défaut : une fois allumée, un interrupteur à côté d'Accélérateurs, par modèle, éteint pour chaque version. Option éteinte, aucun rendu n'est un rendu plus rapide.
- **Un modèle de base est refusé par son nom** : importer le DiT de base de Qwen-Image-2.1, que l'app ne rend pas, le dit maintenant au lieu de le rendre avec les huit pas du Turbo. ([#15](https://github.com/gwenn-ha-dev/Siliconed/issues/15), merci à vekakela)

### silicontrol fait ce que fait la fenêtre

- `rewrite` et `describe` avec le rédacteur de l'atelier, `install writer`, `set accelerators`, `set beta` pour les options Bêta ; l'historique (`remove`, `undo`, `again`, `reuse`, `crop`, `save --format`), les cases d'exploration par leur nom (`g2c3`), `finish`, `sheet` ; `import`, `uninstall` et `library move` (un essai à blanc sans `--yes`) ; Calculer sur un Mac déjà appairé. Tout par les mêmes fonctions que les boutons. L'appairage, l'acceptation d'une licence, Prêter ce Mac et Oublier restent dans la fenêtre.

### Aussi

- **Chaque moteur, forme de poids et opérande que les règles permettent a sa route**, et un test le dit : un trou est listé avec sa raison, jamais découvert sur le Mac d'un utilisateur.
- **Les contrôles de Krea 2** jugent leurs frontières mal conditionnées par des nuages d'ordres de sommation, à chaque pas de la trajectoire ; les contrôles Compact de Krea 2 et de MOSS-Image suivent la route int8 que prend le rendu.
- **Des chiffres sur un MacBook Neo 8 Go** (ENGINE.fr.md) : Anima Turbo 91,5 s, Z-Image Turbo 246,5 s en 1024², Compact.
- **Compiler demande Xcode** : le README et `app.sh` le disent (les Command Line Tools seuls n'ont pas les macros de SwiftUI). Repris du fork de mrdereksutton.

## 0.18

### La carte mesure le Mac, puis planifie chaque calcul à partir de là

- **Un modèle des moteurs de ce Mac, et non plus une table de routes** : la carte mesure ce que le GPU,
  l'unité matricielle du CPU et le Neural Engine calculent chacun, selon la forme (la longueur des
  poids compte, et leur montée sur le Neural Engine aussi), et la part de sa vitesse que chacun garde
  à côté des autres. Chaque produit matriciel et chaque attention d'un rendu sont alors répartis sur
  les moteurs selon ce modèle, jusqu'aux lignes, avant le premier calcul. Chaque rendu compare ce
  qu'a pris chaque sorte de calcul à ce que la carte prévoyait.
- **Le Neural Engine lit les poids int8 tels que publiés** : sur la Compact de Krea 2, de
  Qwen-Image-2.1 et de MOSS-Image, une part des produits tourne sur lui en 8 bits, à côté du GPU. Sur
  un M1 Pro en 1024², toutes les évaluations en pleine taille, ces trois Compact prennent 24 à 37 % de
  temps de moins que leur Standard : Krea 2 140,9 s (213,3), Qwen-Image-2.1 85,8 s (135,6), MOSS-Image
  85,0 s (111,7) ([Les chiffres](https://github.com/gwenn-ha-dev/Siliconed/blob/v0.18/docs/ENGINE.fr.md#les-chiffres)).
- **Une mesure donne toujours une carte** : plus rien n'est orange. La confiance qu'on peut avoir dans
  le chiffre de chaque moteur est écrite à côté (± quelques pour cent), et ce que la mesure a trouvé
  est dit avec son effet sur le plan. Une route qui a mal calculé, ou dont le chargement a arrêté le
  processus de mesure, est écartée, et la mesure continue sans elle.
- **Juste dans la vraie vie** : la carte ne demande plus de laisser le Mac tranquille. Le Moniteur
  d'activité ou une autre fenêtre qui se dessine à côté ne déplacent plus ses chiffres ; les appels
  qui ne s'accordent pas sont lus de leur côté rapide. La mesure lancée par l'app lit maintenant le GPU
  et le Neural Engine ensemble aussi bien qu'une mesure lancée depuis le Terminal.
- **Environ une minute, cinq au plus**, sans aucun modèle : une fois par version, et la même mesure sur
  chaque Mac. La mémoire fixe la taille des sondes, jamais le temps qu'elles prendraient : un Mac plus
  lent ne mesure plus moins que ce dont son plan a besoin, et un départ chargé ne mesure plus le même
  Mac de deux façons.

### Mesurer ce Mac se lit simplement ; une mesure s’applique au rendu suivant

- **La feuille titre chaque colonne** : la vitesse de chaque route, sa part du pic du GPU (les produits matriciels du GPU seulement, le pic dans le titre), « Exact » (✓), puis ce que chaque moteur garde de sa vitesse quand les moteurs travaillent ensemble. La route 8 bits du Neural Engine est listée avec les autres.
- **Une mesure s’applique au rendu suivant**, plus au lancement suivant : jamais à un rendu en cours, si bien qu’un rendu lit toujours un seul plan, du début à la fin. À partir de là, une même graine peut donner une image un peu différente de celle d’avant la mesure.
- **Le rack dit comment les poids sont stockés** : une étiquette sur le DiT, l’encodeur de texte et le VAE (`int8`, `Q8_0`, `Q4_K_M`, `bf16`…), lue sur ce qui est installé, à côté de celle qui dit ce qui calcule (« calcule en fp32 »). Un Mac prêté les publie aussi.

### Atelier de prompts : les entrées d’un rendu, préparées

- **Une fenêtre à part, dans le menu Fenêtre (⌥⌘L)**, ou par la baguette à côté du Prompt du rack :
  des images d’un côté, un texte de l’autre, et dessous une ligne, « Le rack recevra », qui dit ce qui
  est porté. Porter dans le rack remplit les boîtes du rack — son Prompt, où ⌘Z dans le champ (ou
  Édition › Annuler) ramène l’ancien, et ses Images, qui n’ont pas
  d’annulation et dont la ligne dit qu’elles sont remplacées. Rien ne s’applique seul.
- **Chaque image a un rôle** : image de départ (l’image 1, celle que change une édition de
  Qwen-Image-2.1 ; elle donne le format), référence, ou décrire seulement. La première image déposée est
  le départ, les suivantes des références ; sur les modèles qui ne lisent aucune image, elles sont en
  décrire seulement. Trois images au plus.
- **Les sujets nommés viennent ici**, hors du rack et hors des Réglages, où ils étaient un réglage bêta :
  nommez une image, citez-la par `@nom` dans le texte, et l’atelier remet au rack le prompt traduit
  (« la personne de l’image 3 ») et les images, numérotées après le départ et les références. Le rack
  n’en sait rien. Toujours en mémoire seulement ; `silicontrol subjects` et `add "@nom"` restent. Un
  `@nom` ne peut pas se trouver dans un groupe `{a|b}`. Le PNG du rendu garde le prompt que le modèle a
  lu, comme pour tout rendu du rack.
- **Réécrire et Décrire se mêlent dans un seul texte** (bêta), écrit dans le champ au fil du rédacteur :
  Réécrire travaille sur tout, ajouts et retraits marqués ; Décrire écrit au curseur, ou remplit un
  texte vide ; ⌘Z annule l’un comme l’autre.
  Un `@nom` est mis de côté pendant que le rédacteur réécrit, puis remis ; un nom qu’il perd est
  signalé, jamais retiré en silence.
- **Eux seuls attendent** : pendant un rendu, ou sans rédacteur installé, nommer, cadrer, les rôles et
  Porter continuent ; Réécrire et Décrire attendent, sous une phrase.
- **En suivant un autre Mac** : Réécrire et Décrire sont éteints et le disent, tandis que les images,
  les rôles, les sujets et Porter remplissent le rack que vous voyez, qui envoie ses références au Mac
  qui rend.
- **Le rédacteur est un modèle déjà installé** : l’encodeur de texte de Qwen-Image-2.1, Qwen3-VL-8B, mis
  à écrire. Seule sa couche de sortie manque au modèle installé : Installer le rédacteur la télécharge
  du même dépôt, 1,25 Go, par plages d’octets. Il faut Qwen-Image-2.1 installé, et il lit ses couches
  selon un plan choisi dans le budget de mémoire avant le premier mot : sur un Mac de 16 Go, toutes
  celles de la Compact en mémoire ; sur un Mac de 8 Go, ou avec la Standard sur 16 Go, une partie depuis le
  disque à chaque jeton, plus lentement.
- **Nos consignes, une par modèle**, tirées de ce que chaque éditeur dit de ses prompts : chaque élément
  du prompt est gardé, le texte entre guillemets mot pour mot, rien n’est retiré, adouci ni moralisé.
- **Jamais pendant un rendu** : une image qui démarre arrête le rédacteur, et Réécrire et Décrire attendent.
- **Ses poids sont rendus après chaque geste**, si bien que la mémoire du Mac est libre entre deux :
  sur un M1 Pro avec la Compact, le premier mot vient après environ 10 s pour Réécrire et 25 s pour
  Décrire, qui lit d’abord l’image, puis environ 12 jetons par seconde, sur le GPU.
- **Vérifié contre la référence** : le décodage glouton donne les mêmes jetons que transformers en fp32
  (`siliconed check qwen-image-2.1 writer`).

### Menus et Réglages remis en ordre ; VoiceOver peut tout piloter

- **Un menu Aide qui aide** : Aide de Siliconed (ce guide), Aide de la télécommande (celui de `silicontrol`), Signaler un problème…, puis Mesurer ce Mac….
- **Rendre à nouveau (même graine)** remplace « Refaire » (⌘R) ; le champ du lot du rack s'appelle maintenant **Lot**.
- **Fenêtre › Afficher Siliconed** ramène la fenêtre (⌘N disparaît), **Fermer la fenêtre** retrouve ⌘W, le Plein écran passe à ⌃⌘F, et « Copier la commande silicontrol » devient **Copier comme commande de Terminal**.
- **Générer s'efface** dans le menu Rendu quand le panneau d'exploration, l'Atelier de prompts ou les Réglages sont la fenêtre active, si bien que ⌘↩ atteint le bouton de cette fenêtre.
- **Réglages › Avancé** se lit Ce Mac, Ligne de commande, puis **Bêta** : Plus de solveurs (ex-Mode développeur) et Forces de LoRA négatives, avec le badge Bêta que portent aussi Réécrire et Décrire. Le choix de la comparaison a quitté les Réglages pour la barre d'outils du canevas, et Mesurer ce Mac a quitté la fenêtre Modèles.
- **Vider l'historique…** ne demande rien quand toutes les images sont enregistrées (⌘Z le rend) ; « Accepter et rendre » n'est plus le bouton par défaut, si bien que Retour ne peut plus accepter une licence par mégarde.
- **VoiceOver** : des étiquettes sur tous les boutons-icônes, sur les images (lues comme leur prompt), sur les tuiles du rack et sur la progression, qui parle maintenant en pourcentage ; le rideau est un seul élément ajustable (haut et bas déplacent la ligne, ou changent l'image en mode Alterner) ; la bulle d'information est annoncée. Les cibles des petits boutons de fermeture et d'arrêt passent à 24 pt, et Réduire les animations coupe maintenant toutes celles de l'app.
- **Les touches restent au contrôle qui les a** : avec un curseur, un stepper ou un bouton actif, les flèches et Espace sont les siennes, pas celles de l'historique.
- **Petites choses** : « Revenir à 0,8 » dans le menu contextuel d'une LoRA ; le pied du rack et l'interrupteur de l'aperçu disent ce qu'ils changent (l'aperçu ne change pas l'image) ; les durées suivent le format du système.

### Une graine, l’image de diffusers, sur les cinq modèles

- **La même graine donne désormais le même bruit de départ que diffusers sur Z-Image, Anima et Krea 2**,
  comme Qwen-Image-2.1 et MOSS-Image le faisaient déjà : le `torch.randn` de PyTorch, reproduit au bit
  près. La même graine donne donc une autre image sur ces trois, une fois, et c’est maintenant celle
  dont part diffusers. Qwen-Image-2.1 et MOSS-Image ne bougent pas d’un bit.

### Corrigé

- **L'édition avec une image de référence plantait sur certains Mac (M4, macOS 26.6)** : les têtes d'attention de 72 de large de Qwen3-VL tournent maintenant complétées à 128, exactement. Le diagnostic du rapporteur désignait directement la cause. ([#11](https://github.com/gwenn-ha-dev/Siliconed/issues/11))

### Aussi

- **Une seule roue par rendu**, dans la progression sous l’image ; le panneau de gauche garde sa
  largeur quand la taille passe au carré.
- **Le Mac sur lequel on calcule, à côté de Chaîne** : son icône, comme dans « À propos de ce Mac »,
  grisée tant qu'il n'est pas mesuré ; celle de l'autre Mac quand on calcule dessus.
- **Le pied du rack dit en quoi calcule la version installée** : la Standard en fp32 de bout en bout, chaque étage vérifié contre la référence ; une Compact ou une Légère en fp32 sur des poids 8 ou 4 bits tels que publiés, avec une partie du DiT en fp16 sur le Neural Engine quand il est allumé.
- **La barre de progression du Dock bouge.** Elle ne l'a jamais fait : la vignette dessine maintenant elle-même l'icône et la barre.
- **Les métadonnées Civitai de MOSS-Image** créditent la page SFT et la LoRA DMD sous laquelle tournent ses 8 pas, si bien qu'un Remix sur Civitai reçoit toute la recette.
- **Partager la carte est une option** : sous Partager… dans Mesurer ce Mac, jamais le bouton par défaut.
- **La molette d’une souris zoome** sur l’image et dans le rideau, vers le curseur ; une molette horizontale
  déplace toujours l’image, et le trackpad ne change pas. ([#10](https://github.com/gwenn-ha-dev/Siliconed/issues/10))
- **Alterner**, à côté de Côte à côte et Rideau : deux images une à la fois, au même endroit et au même
  zoom ; un clic, ou ← →, montre l’autre. ([#10](https://github.com/gwenn-ha-dev/Siliconed/issues/10))
- **Le rendu plus rapide se choisit par modèle**, comme le Neural Engine : allumé par défaut sur la
  Compact et la Légère, éteint sur la Standard, qui reste l'image contrôlée contre la référence. Le
  choix est gardé avec l'image, Rendre à nouveau redonne le même ; `silicontrol set faster-rendering
  on|off --model ID` règle celui d'un modèle, `silicontrol models` donne celui de chacun. **Sur une
  Standard, un rendu aux réglages par défaut prend donc plus de temps qu'en 0.17**, pour la recette en
  pleine taille. Si vous aviez éteint le rendu plus rapide, il reste éteint pour vos modèles.
- **Le rendu plus rapide, mesuré** : sur la Compact en 1024², il retire 31 % du temps d'un rendu sur
  Krea 2, 21 % sur Z-Image, 17 % sur Qwen-Image-2.1, 19 % sur Anima et 7 % sur MOSS-Image.

## 0.17

### Calculer sur un autre Mac

- **Rendu › Calculer sur** fait passer toute la fenêtre sur un autre Mac du réseau qui a Siliconed :
  un MacBook au salon calcule sur le Mac mini de la pièce d'à côté. La file, l'avancement, l'aperçu,
  l'historique, les modèles, la bibliothèque, les licences et la carte des capacités sont ceux de
  l'autre Mac ; le formulaire, la sélection, les exports et le presse-papiers restent sur le vôtre. Un
  menu vous ramène. Jamais deux vues à la fois : un menu « Sur : » à côté de Chaîne dit où l'on
  calcule, et le rack porte un liseré bleu tant que la liaison tient.
- **Appairage par un code à six chiffres** affiché sur les deux écrans et accepté sur le Mac prêteur ;
  puis TLS 1.2 avec une clé par Mac appairé (gardée au Trousseau), rien en clair sur le réseau. Le Mac
  prêteur ouvre le prêt dans Réglages › Autres Mac.
- **Tout ce que vous faites ici marche là-bas** : rendus, éditions avec vos références, variations,
  grilles et explorations, agrandissement et recadrage, sujets nommés, annulation ; installer un modèle
  ou importer une LoRA sur le Mac prêteur (en retirer un attend un clic sur ce Mac) ; le mesurer.
  Chaque Mac ne voit que ses propres travaux et images. `silicontrol` suit « Calculer sur ».

### La carte des capacités, refaite

- **La carte choisit maintenant une route pour chaque calcul d'un rendu**, et non un interrupteur pour
  tous : chaque produit matriciel à chaque hauteur, chaque attention, sur le GPU seul, à côté de
  l'AMX, à côté du Neural Engine ou des trois, avec les poids élargis ou lus tels que publiés. Sur un
  Mac où le Neural Engine gagne, il sert là où il gagne.
- **La carte ne connaît aucun modèle** : elle mesure une grille fixe de produits et d'attentions qui
  couvre les formes dont tout modèle est fait, la même sur tous les Mac, quoi qu'il soit installé.
  Installer, retirer ou ajouter un modèle ne demande jamais de nouvelle carte, et un Mac sans aucun
  modèle la mesure entière.
- **Tout format, toute forme** : un calcul que la carte n'a pas mesuré (une image en 1024×1536, une
  édition) prend la route du plus proche qu'elle a mesuré, et seule une forme loin de toutes reste sur
  le GPU seul. Avant, tout ce qui sortait des formats mesurés tournait sur le GPU seul.
- **Le Mac le plus lent tient sa minute** : une route pas encore chronométrée sur une forme se juge
  sur ses temps aux autres, et chaque seconde de la carte va où elle tranche le plus. Sur un MacBook
  Neo, la carte manquait de temps avant d'atteindre le Neural Engine ; elle le trouve désormais sur
  tous les produits qu'elle mesure, 1,7 à 2,7 fois plus vite que le GPU seul.
- **Mesurée comme un rendu tourne** : chaque route est chronométrée contre la plus simple en
  alternance, si bien qu'un Mac qui chauffe ou tourne sur batterie compare à conditions égales ; les
  routes sont choisies au régime chaud d'un rendu de quelques minutes, avec un témoin par moteur. Un
  produit est chronométré une fois sur les moteurs et décidé pour chaque forme sous laquelle ses poids
  peuvent être publiés. Environ une minute.
- **Verte quand la mesure est complète et juste**, et non quand le Mac était au repos : la chaleur, la
  batterie et le mode Économie d'énergie sont écrits à côté de la carte, et ne la rendent plus orange.
- **Sous le budget mémoire** : le besoin de la carte est calculé avant son premier produit, comme celui
  d'un rendu ; elle tient maintenant sous B sur un Mac de 8 Go (elle montait à 4,9 Go).
- **Chaque rendu vérifie la carte** : ce que chaque calcul a coûté contre ce que la carte prédisait ; un
  écart corrige la carte au lancement suivant, ou la fait refaire.

### Aussi

- **L'app en japonais et en chinois simplifié.**
- **Plus légère** : 19 Mo installée au lieu de 25, les binaires sans leurs symboles de débogage ; le même code.
- **Les Réglages en trois onglets** : Général, Autres Mac, Avancé.
- **Un seul calendrier** : celui de ComfyUI disparaît ; l'officiel est le seul.

## 0.16

### Un cinquième modèle : MOSS-Image

- **[MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)**, de l'équipe OpenMOSS, rejoint
  Krea 2, Z-Image, Qwen-Image-2.1 et Anima. Un DiT mono-flux de 5,1 milliards de paramètres qui lit
  le prompt avec Qwen3.5-9B, un modèle de langage hybride (trois couches sur quatre en attention
  linéaire, Gated DeltaNet, nouvelle dans le moteur), et décode avec le VAE de FLUX.2.
- **MOSS-Image est en bêta**, et l'app le dit (un badge « Bêta » sur sa carte et dans Modèles) : sa
  recette en 8 pas est la LoRA de la communauté, pas celle de son éditeur. Il sort de bêta quand
  OpenMOSS publie sa propre version rapide.
- **Sa recette est celle de la communauté** : son éditeur n'a pas publié de version rapide, alors
  Siliconed fait tourner MOSS-Image-SFT sous la [LoRA DMD de lodestones](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)
  à force 1 : 8 évaluations, sans CFG. La LoRA est gardée à côté des poids en fp32, jamais fusionnée :
  fusionnée dans les poids bf16, ses deltas se perdraient dans l'arrondi. Texte vers image ; ni
  Détail, ni édition.
- **Vos LoRA** s'empilent par-dessus celle des 8 pas : la disposition de ComfyUI et d'ai-toolkit (le
  `qkv` fusionné de l'attention, séparé exactement), celles de kohya et de diffusers. Les LoRA
  entraînées sur MOSS-Image Base s'appliquent comme la communauté s'en sert. Le ΔW de chaque module
  importé est égal à celui que PyTorch calcule depuis le fichier publié.
- **Temps** : sur un M1 Pro de 16 Go, graine 42, 8 évaluations, en file dans l'app : 1024² en 107,7 s
  en Compact, 107,3 s en Standard ; 1024×1536 en 174,2 s dans les deux.
- **Le rendu plus rapide n'y prend qu'une évaluation en demi-taille**, pas trois : dès la deuxième,
  MOSS-Image lisse la peau et adoucit le détail fin là où les autres modèles le gardent. 8 % de temps
  en moins à 1024² (116,9 s avec toutes les évaluations en pleine taille).
- **L'aperçu s'affiche pendant le rendu**, comme pour les autres modèles : une projection des
  128 canaux du latent FLUX.2 vers la couleur, ajustée sur douze rendus.
- **Vérifié contre la référence**, étage par étage : le tokenizer et le calendrier au bit près, les
  32 couches de l'encodeur de texte, le débruiteur avec et sans la LoRA, la trajectoire de 8 pas et
  le décodeur, chacun au témoin fp64 là où la référence porte sa propre erreur. En 512², la sortie du
  débruiteur est à 1,3·10⁻⁶ du résultat exact, celle de la référence à 1,4·10⁻⁶. Sous le Neural
  Engine, le débruiteur des deux versions reste dans l'erreur propre au bf16 plus 25 %, comme pour
  les autres modèles.
- **Standard ou Compact** : 27,5 Go (les bf16 de l'éditeur, la LoRA en fp32) ou 17,9 Go (le DiT et
  l'encodeur de texte en int8 convrot, tels que Comfy-Org les publie) ; la Compact est présélectionnée,
  comme pour les autres modèles (sur 8 Go aussi, faute de Légère), avec le Neural Engine allumé par défaut. Pas encore de Légère : un
  DiT en 4 bits est publié, pas encore vérifié.
- **Dans le budget** : son besoin en mémoire est calculé à partir des formes du modèle avant le
  premier calcul. Pic de l'app : 2,4 Gio à 1024², 2,8 Gio en 1024×1536, dans les deux versions.
- **Licence** : Apache 2.0, LoRA comprise. Usage commercial permis.

### Sur chaque Mac

- **Le premier lancement après une mise à jour ne va plus moins vite** : quand le premier geste était
  une exploration, une grille ou `silicontrol add`, la session ignorait la mesure de ce Mac et tournait
  sur les défauts — l'AMX éteint, environ 20 % par pas sur un M1 Pro. `silicontrol status` dit
  désormais la mesure qu'emploie la session.
- **Une mesure prise hors repos se refait** : mesurés sur un Mac chaud, en mode économie d'énergie ou
  avec un swap qui monte (une autre app qui presse la mémoire), les choix servent quand même, la puce
  de la Chaîne reste orange, et le prochain lancement au repos mesure à nouveau avant son premier
  rendu — une fois.
- **Une mise à jour qui ne touche pas le moteur garde la mesure de ce Mac** : la mesure suit les sources
  du moteur et son compilateur, plus le build de l'app ; une mise à jour du moteur fait mesurer à nouveau.
- **macOS 26 ou plus** : la seule version sur laquelle Siliconed a jamais été mesuré et contrôlé.
  L'app ne s'installe plus sur macOS 15.

## 0.15

### La Compact par défaut

- **La Compact est désormais présélectionnée, et dite recommandée,** quand vous installez un modèle
  sur un Mac de plus de 8 Go (la Légère reste présélectionnée sur 8 Go). Sur un M1 Pro, elle rend aussi vite que la Standard, ou plus, prend moitié moins de place sur le disque, et le Neural Engine y est
  allumé par défaut. Un modèle déjà installé garde sa version ; les trois restent à un clic.
- **La précision complète ne coûte presque rien.** La Standard, les poids bf16 de l’éditeur
  calculés en fp32, prend le temps de la Compact à 4 % près sur Z-Image et Anima, et 6 à 10 % de
  plus sur Krea 2 et Qwen-Image-2.1, dont les poids ne tiennent pas en mémoire en pleine précision
  et sont relus sur le disque à chaque pas. Tous les chiffres : [Les chiffres](ENGINE.fr.md#les-chiffres).

### Des images plus grandes, des pics plus bas

- **Plus de plafond d’aire : le budget mémoire de ce Mac décide.** Le sélecteur de format propose
  1536² et 2048², grisés avec le Mac qu’il leur faut là où le budget les refuse. Anima Turbo rend
  du 2048² sur un Mac de 16 Go, avec un pic de 5,4 Go.
- **Des pics plus bas, les mêmes pixels** : les poids sont lus sur le disque quelques tenseurs à la
  fois, et non plus une couche à la fois — 0,8 à 1,4 Go de moins pour Krea 2, 1,1 Go pour Z-Image,
  0,5 Go pour Qwen-Image-2.1.
- **Corrigé : la mémoire de Krea 2 montait pendant le débruitage** (des objets libérés seulement à
  la fin du rendu).

### Vérifiez nos nombres chez vous

- **`siliconed check <modèle>`** compare chaque étape d’un modèle à l’implémentation de référence,
  sur votre Mac, contre des goldens que vous écrivez avec les scripts de `tools/oracle/` et dont nous
  publions les empreintes. `--neural-engine` juge l’arithmétique du Neural Engine, `--variant
  compact|light` la Compact et la Légère contre la référence exécutée sur les poids publiés par le
  tiers. La commande est livrée dans l’app (`Contents/Helpers`) : elle vérifie le moteur même avec
  lequel l’app rend, sans Xcode. Comment, et ce que ça coûte : [VERIFY.fr.md](VERIFY.fr.md).
- **`silicontrol measure`** refait nos temps et nos pics avec la seule app : une série de rendus
  entre deux témoins, le pic mémoire échantillonné de l’app, les swap-outs, les lectures disque et
  l’empreinte de chaque image, en TSV. `silicontrol set faster-rendering on|off` bascule le rendu
  plus rapide comme les Réglages.

### Recadrer et enregistrer

- **Recadrer** une image rendue ou une référence d’édition : C pour entrer, poignées aux coins et
  aux côtés, règle des tiers pendant le geste, Retour pour accepter, Échap pour annuler ; jamais
  sous 512 px de côté. Le recadrage est une nouvelle entrée de l’historique ; l’original reste.
- **Enregistrer en PNG, JPEG ou HEIC** ; le dernier format est retenu. JPEG et HEIC ne portent
  aucune métadonnée.

### Le moteur

- **Les grands formats partagent leur attention** entre le GPU et le CPU à la part que la mesure de
  ce Mac trouve la plus rapide, le softmax des têtes du CPU en une passe NEON.
- **Un chemin à activations bf16** pour les produits du débruiteur, choisi par Mac par sa mesure,
  jugé contre diffusers en bf16 ; éteint sur le M1 Pro, où il ne gagne pas.
- **Ce Mac est mesuré à nouveau** avant le premier rendu après la mise à jour, environ une minute.

## 0.14

### Le Neural Engine

- **Le Neural Engine du Mac rejoint le GPU** dans les produits matriciels du modèle d’image, là où
  la mesure de ce Mac trouve la paire plus rapide que le GPU seul. À côté de l’unité matricielle du
  CPU, il prend la forme d’un produit partout où il garde 90 % de sa vitesse, pour l’énergie qu’il
  épargne. Il calcule en fp16 : chaque colonne de poids et chaque ligne d’activations est remontée
  d’une puissance de deux dans la plage du fp16, puis ramenée en fp32, et les lignes qui débordent
  retournent au GPU. Les encodeurs de texte et le VAE ne s’en servent jamais.
- **Votre choix, par modèle** : le tag **fp32** du module DiT du rack le bascule. **Éteint par
  défaut sur la Standard**, qui reste les poids de l’éditeur calculés en fp32, son image vérifiée
  contre la référence ; **allumé par défaut sur la Compact et la Légère**, dont les poids en 8 et
  4 bits font déjà une autre image. Le tag affiche **fp32 · ANE** quand il est allumé, et une image
  calculée avec lui porte `neural-engine` dans ses métadonnées. Là où la mesure a laissé le Neural
  Engine éteint, il n’y a rien à choisir.
- **Sur un M1 Pro**, 1024², Standard, rendu plus rapide : de 16 à 26 % d’énergie en moins par image,
  et aussi vite ou plus — Krea 2 135,4–137,4 s au lieu de 144,6–144,9 s, Z-Image 83,4–84,0 s au lieu
  de 86,8–93,9 s, Qwen-Image-2.1 99,9–100,2 s au lieu de 103,6 s. L’image bouge d’un dixième de
  niveau en moyenne sur Z-Image et Qwen-Image-2.1 ; Krea 2 garde sa scène, son visage et sa lumière,
  et ses plus fins détails bougent. Tous les chiffres : Le Neural Engine.
- **Huit bits contre huit bits** : Z-Image Compact en 1024², avec le rendu plus rapide et le Neural
  Engine (tous deux par défaut), rend en 81,1–83,2 s ; le `q8p` 8 bits par défaut de Draw Things,
  en 135,0–144,2 s sur le même Mac.
- **Ce Mac est mesuré à nouveau** avant le premier rendu après la mise à jour, environ une minute,
  comme après chaque version : la mesure comprend désormais le Neural Engine, sur les produits
  propres à chaque modèle.
- **La télécommande** : `silicontrol add --ane` ou `--no-ane`, comme un clic sur le tag ;
  `neural_engine` dans `models`, dans les travaux et dans les images.

### Ouvrir un modèle de Hugging Face dans l’app

- **L’app ouvre les liens `siliconed://hf`**, relayés par une page du site qui propose le .dmg
  quand l’app n’est pas installée : ce qu’ouvre le bouton « Use this model » de Hugging Face, une
  fois que Hugging Face référence Siliconed. Le dépôt propre d’une famille ouvre son installation ;
  tout autre dépôt liste les fichiers `.safetensors` et `.gguf` que l’app pourrait importer — chacun
  jugé sur son en-tête avant tout téléchargement —, avec leur taille et leur licence. Le fichier
  choisi est téléchargé, vérifié, puis importé comme un fichier déposé. Rien du lien n’est cru sur
  parole.
- **Plus de LoRA s’importent** : un `alpha` entier (comme l’enregistre sd-scripts) est lu au lieu
  d’être refusé ; une LoRA qui ne touche que l’attention trouve sa famille d’après les formes des
  modèles installés, quand une seule la prend tout entière ; un fichier LyCORIS ou une LoRA
  d’encodeur de texte est refusé avec son propre message au lieu d’être pris pour autre chose.

### Moins de téléchargements

- **Un encodeur de texte ou un VAE que vous avez déjà est pris au lieu d’être téléchargé.** Déposé
  sur l’app, un fichier égal en taille et en SHA-256 à l’un de ceux qu’une installation récupère —
  les encodeurs 8 bits de Z-Image, Qwen-Image-2.1 et Krea 2, l’encodeur bf16 de Krea 2, les
  encodeurs de la Standard, le VAE de chaque famille — est copié là où le téléchargement l’aurait
  mis, puis vérifié comme un téléchargement.

### Des prompts plus longs

- **Chaque modèle lit jusqu’à 1 024 tokens de prompt**, et refuse un prompt plus long avec un
  message. Jusqu’à la 0.13, Z-Image, Anima et Krea 2 ignoraient sans rien dire tout ce qui dépassait
  512 tokens, comme les pipelines de référence par défaut, et Qwen-Image-2.1 refusait au-delà de 512.
  Un prompt de moins de 512 tokens donne la même image qu’avant.

### Corrigé

- **Une LoRA entraînée avec un rang différent par couche affichait « rang 0 »** dans la fenêtre
  Modèles et dans l’infobulle du rack ; elle affiche maintenant son étendue, « rangs 2–57 » pour
  inCase sur Anima.

## 0.13

### Votre bibliothèque sur un autre disque

- **Les Réglages déplacent les modèles** sur un disque externe ou un partage réseau, ouvrent une
  bibliothèque qui s’y trouve déjà, ou la ramènent sur le Mac. Chaque fichier est copié, relu et
  comparé (SHA-256) avant que rien ne bascule ; l’ancien emplacement est vidé en dernier. Arrêtée ou
  en échec, la bibliothèque reste telle quelle, et un nouvel essai garde les fichiers déjà vérifiés.
  Un disque FAT, un dossier en lecture seule ou une autre bibliothèque sont refusés avant le premier
  octet. ([#2](https://github.com/gwenn-ha-dev/Siliconed/issues/2))
- **Un rendu ne lit jamais l’autre disque.** Dès qu’un modèle est choisi, ce qu’il lit est copié sur
  le Mac le temps de la session (`~/Library/Caches/Siliconed` ; plusieurs modèles gardés, le moins
  récemment servi évincé, 5 Go toujours laissés libres), puis effacé quand l’app quitte — après un
  plantage, au lancement suivant. La même graine donne la même image que depuis le disque du Mac.
- **Ce qui appartient au Mac y reste** : les licences acceptées, la mesure de ce Mac, le cache de
  rendu. Débranché, le disque est signalé : rien ne se rend avant son retour, et jamais une
  bibliothèque vide ne prend sa place. La télécommande et la ligne de commande suivent une
  bibliothèque déplacée.

### Un modèle importé avant sa famille

- **Déposer un fine-tune avant que sa famille soit installée** (un checkpoint Civitai ou Hugging
  Face de Z-Image, Qwen-Image-2.1, Anima ou Krea 2) ouvre désormais l’installation de cette famille,
  le même panneau que dans la fenêtre Modèles : la licence en entier, la place, l’encodeur de texte et
  le VAE — jamais le DiT de la famille, puisque le fichier apporte le sien. Une fois l’installation
  faite, le fichier est importé, et la licence acceptée là le couvre : pas de seconde feuille à son
  premier rendu. Jusqu’à la 0.12, l’app disait seulement d’installer la famille d’abord.
  ([#5](https://github.com/gwenn-ha-dev/Siliconed/issues/5))
- **Un téléchargement refusé par Hugging Face** (HTTP 401 ou 403) ne renvoie plus à un terminal pour
  se connecter : aucun dépôt d’où l’app installe ne demande de compte. Le message désigne maintenant
  ce qui refuse — un proxy, un VPN, un pare-feu.

### Corrigé

- **Un rendu pouvait sortir entièrement non fini** (Z-Image en 1024² sous une LoRA, à certaines
  longueurs de prompt) : le produit matriciel fp32 rapide d’Apple écrit parfois des valeurs invalides
  dans certains tampons de sortie. Chaque tampon et chaque forme sont maintenant vérifiés une fois,
  et recalculés dans un tampon neuf en cas de faute ; les mêmes bits partout ailleurs, sans coût
  mesurable.
- **Détail sur Qwen-Image-2.1** : Plus et Maximum ne changent plus la personne. Calibrés sur la LoRA
  à 6 pas qu’employait la famille avant la 0.10, ils pesaient sur des pas où le Turbo décide encore
  le visage ; ils ne touchent plus que la dernière évaluation (Plus 1,3, Maximum 2) : la même
  personne, une texture plus fine. Normal ne change pas, au bit près.
- **La feuille de licence d’un modèle importé** dit que le modèle d’image est le fichier importé, et
  donne les licences de l’encodeur et du VAE de la version installée — ceux d’une Compact ou d’une
  Légère viennent de tiers.
- **Deux conversions du même modèle à la fois** (l’app et la ligne de commande, par exemple) ne
  vident plus le fichier en cours l’une de l’autre : la seconde est refusée.
- **Les métadonnées des rendus Krea 2** nomment la page Civitai qui porte le même fichier bf16 :
  Civitai reconnaît le modèle.
- Deux réglages du moteur qu’aucune mesure de Mac ne choisissait (attention en demi-précision,
  élargissement GPU) sont retirés ; les chemins par défaut ne changent pas, au bit près.

## 0.12

### Un quatrième modèle : Krea 2 Turbo

- **[Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo)**, de Krea, rejoint Z-Image Turbo,
  Qwen-Image-2.1 et Anima dans l’app, sans le mode développeur. Un DiT de 12,9 milliards de
  paramètres, le plus gros des quatre et le plus lent, qui lit le prompt avec Qwen3-VL-4B (douze de
  ses couches, fondues par une fusion apprise) et décode avec le VAE de Qwen-Image. Des images
  esthétiques, de la photographie à la peinture.
- **Sa recette** : 8 évaluations, sans CFG. Texte vers image, les formats rectangulaires, les quatre
  solveurs en mode développeur, chacun vérifié contre diffusers sur le calendrier de Krea ; les LoRA (format
  d’ai-toolkit, lues comme diffusers et PEFT les lisent ; ComfyUI donne la même mise à jour),
  appliquées entières sur la Compact et la Légère et jugées contre la référence, modules du temps
  compris ; ni édition par instruction ni Détail : sur ce modèle, sa cloche tombe là où l’image se
  décide encore, et la redessine au lieu de l’affiner. Les variations subtiles prennent 0,05 (0,1
  change la personne).
- **Les temps** : sur un M1 Pro de 16 Go, Standard, graine 42, 8 évaluations, mis en file dans l’app :
  1024² en 145,6 s, 1024×1536 en 216,9 s avec le rendu plus rapide (ci-dessous, allumé par défaut) ;
  221,1 s et 355,3 s avec toutes les évaluations en pleine taille.
- **Vérifié contre la référence** : à 1024², la sortie du débruiteur est à 1,44·10⁻⁴ de diffusers
  en fp32.
- **Standard, Compact ou Légère** : 34,4 Go (le bf16 de l’éditeur), 19,5 Go (le DiT et l’encodeur
  de texte en int8 convrot, tels que Comfy-Org les publie) ou 12,8 Go (le DiT en GGUF Q4_K_M, tel que
  vantagewithai le publie, avec l’encodeur de texte de la Compact). La Compact et la Légère sont
  vérifiées au bit contre leur déquantification de référence.
- **Rien ne vient du dépôt de Krea lui-même** : il demande un compte Hugging Face, et l’app n’a pas
  de connexion. Chaque fichier vient d’une copie ouverte prouvée identique : le DiT et l’encodeur de
  texte de Comfy-Org (le DiT, le même fichier ; l’encodeur, égal tenseur pour tenseur), le VAE de
  Qwen-Image (le VAE fp32 de Krea est son bf16 élargi, valeur pour valeur), le tokenizer de
  Qwen-Image-2.1-Turbo (le même fichier) ; les fichiers de configuration de Krea sont embarqués tels
  que publiés. La feuille de licence le dit, et montre la fiche de chaque dépôt d’où l’on télécharge.
- **Dans le budget** : son besoin de mémoire est calculé d’après les formes du modèle avant le
  premier calcul, comme pour les trois autres. Pics à 1024², le moteur seul : 3,07 Go en Standard
  (3,51 Go en 1024×1536), 2,20 Go en Compact, 1,35 Go en Légère.
- **Licence** : Krea 2 Community. Usage commercial sous 1 M$ de chiffre d’affaires annuel ; un
  filtre de contenu est obligatoire quand le modèle est déployé. L’app montre la licence en entier
  avant le premier octet téléchargé, avec l’attribution qu’elle demande.

### Rendu plus rapide, allumé par défaut

- **Un nouveau réglage, en tête des Réglages, allumé par défaut, pour les quatre modèles.** Dès 1024 px
  de chaque côté (1024², 1024×1536, 1536×1024…), les premières évaluations se font sur la grille en demi-taille — 3 sur 8
  pour Z-Image, Qwen-Image-2.1 et Anima, 4 pour Krea 2, dont le calendrier décalé garde ses premiers
  niveaux de bruit plus hauts —, puis le reste en pleine taille. Toujours 8 évaluations ; une
  évaluation en demi-taille coûte environ un quart d’une pleine. Aucun format portrait ou paysage
  usuel n’en profite : la moitié de 832×1216 passerait sous 512 px d’un côté.
- **Les temps**, sur un M1 Pro de 16 Go, Standard, graine 42, mis en file dans l’app (allumé /
  éteint) : en 1024², Z-Image 84,5 / 117,7 s, Qwen-Image-2.1 103,7 / 142,7 s, Anima 32,7 / 44,4 s,
  Krea 2 145,6 / 221,1 s ; en 1024×1536, allumé : 131,0 s, 161,7 s, 52,5 s et 216,9 s (Krea 2
  éteint : 355,3 s). En Légère, allumé, à 1024² : Z-Image 90–91 s, Qwen-Image-2.1 111,0 s, Anima
  35,4 s, Krea 2 153,8 s — la Légère économise le disque et la mémoire (pic de Krea 2 dans l’app :
  1,55 Go), pas le temps.
- **Pourquoi c’est propre cette fois.** Les pas en demi-taille retirés dans la 0.8.2 décimaient
  l’état et agrandissaient la vitesse : cette vitesse ne portait pas de haute bande, si bien que le
  bruit fin de l’état n’était jamais retiré pendant qu’ils tournaient (du sable sur la peau et les
  murs), et le repliement de la décimation arrivait au modèle comme une texture (du craquelé).
  Désormais la demi-grille reçoit la moyenne 2×2 de l’état plus la basse bande du bruit de départ
  — sans repliement, au bon niveau de bruit —, et la vitesse ramenée en pleine taille est celle qui
  mène l’état complet à l’estimation propre agrandie : elle retire le bruit fin au rythme d’un pas
  plein, et l’état reste exactement sur le chemin de la recette. Le nombre d’évaluations en demi-taille de chaque modèle a été
  jugé à l’œil sur deux prompts, un portrait et la bibliothèque, à la même graine : ni sable ni craquelé, taches de rousseur, cheveux et dos des
  livres intacts ; un pas de plus, et les taches de rousseur pâlissent, les étagères virent aux
  blocs.
- **Une autre image, pas une image dégradée.** À la même graine, l’image n’est pas celle de la
  recette en pleine taille : la composition se décide dans les premiers pas (la même scène, parfois
  une autre personne). Pas avec une LoRA, Détail, une édition, un autre nombre de pas ni un autre
  calendrier.
- **Éteint, rien ne bouge** : toutes les évaluations en pleine taille, les mêmes bits qu’avant,
  l’image vérifiée contre diffusers. Les écarts à la référence publiés pour chaque modèle valent pour
  cette image-là.

### Le moteur mesure votre Mac avant son premier rendu

- **Aucun rendu sans la carte de ce Mac.** Avant le tout premier rendu, et de nouveau dès que le Mac,
  macOS ou l’app change, l’app mesure la puce, en 30 à 40 secondes environ et sans aucun modèle, puis
  rend avec ce qu’elle a trouvé ; la barre latérale le dit pendant la mesure. Jusqu’à la 0.11, la
  carte était facultative, et les valeurs par défaut étaient celles d’un M1 Pro.
- **Ce qu’elle mesure** : les vrais produits matriciels des blocs des quatre DiT sur le GPU, sur
  l’unité matricielle du CPU (AMX) et sur les deux à la fois, à plusieurs profondeurs et largeurs ;
  l’attention par trois noyaux ; des produits lus directement sur les poids int8 et GGUF Q8_0
  publiés ; des produits bf16 sur les unités tensorielles du GPU (macOS 26, Metal 4). Chaque sortie
  est vérifiée contre le résultat exact, calculé en double précision.
- **Ce qu’elle décide** : un noyau ne s’allume que s’il a calculé juste et bat le défaut d’au moins
  5 %, ou de la dérive que la mesure elle-même a vue si elle est plus grande, aux tailles d’une image
  512² comme d’une image 1024². La co-exécution GPU + AMX, allumée d’après le nom de la puce jusqu’à
  la 0.11, est désormais éteinte partout sauf si la mesure la trouve plus rapide, et la part de
  chaque unité se calcule d’après la forme de chaque produit au lieu d’une part figée. Sur le M1 Pro
  (18/10/2026) : co-exécution allumée (×1,30), attention partagée par têtes entre le GPU et le CPU
  allumée (×1,49, désormais aussi pour les têtes groupées de Krea 2), attention flash éteinte (×1,05,
  dans la marge), produit int8 allumé, produit Q8_0 éteint (×0,43), produit tensoriel bf16 éteint
  (×0,53). Une autre puce décide d’après ses propres mesures.
- **Les poids 8 bits publiés, lus tels quels** : là où la carte les allume, les poids int8 des
  versions Compact (comme celles de Krea 2 et de Qwen-Image-2.1) et les poids GGUF Q8_0 (la Compact
  d’Anima) sont multipliés tels que publiés, au lieu d’être d’abord élargis en fp32 ; les activations
  et les sommes restent en fp32. Là où les unités tensorielles du GPU multiplient plus vite, les
  poids bf16 de l’éditeur se lisent de la même façon. Chaque chemin est vérifié contre la référence.
- **La carte change la vitesse, pas l’image** au-delà de l’arithmétique qu’elle a vérifiée ; le même
  Mac avec la même carte donne toujours les mêmes bits.
- **« Chaîne », en tête du rack, ouvre la mesure** : orange, avec sa puce, tant que ce Mac n’est pas
  mesuré, puce verte ensuite. **Mesurer ce Mac** (menu Aide) montre la carte et ce qu’elle
  a décidé ; « Ouvrir le signalement » copie désormais le rapport et ouvre un court formulaire GitHub où le
  coller, le rapport ne tenant plus dans un lien ; « Copier le JSON » sert à qui l’envoie autrement.

### Plus près de la référence, jusqu’à l’arrondi

- **L’arithmétique arrondit là où la référence arrondit** : les pas d’Euler, le correcteur d’UniPC
  (résolu comme LAPACK), les pas de temps entiers que diffusers donne au DiT sous DPM++ 2M et UniPC,
  les calendriers de Z-Image, d’Anima et de Krea 2, les tables de positions rotatives de chaque
  modèle, et les résidus à porte et modulations (a·b + c en deux arrondis, comme torch le calcule).
  **Chaque image change de quelques unités sur le dernier chiffre**, et chaque modèle reste à la
  distance de la référence elle-même d’un calcul fp64 : une image faite avec la 0.11 ne ressort plus
  au bit.
- **Z-Image en 832×1216 et 1216×832 change d’image** : ses jetons d’image sont maintenant complétés à
  un multiple de 32, comme le fait diffusers ; ces deux formats avaient 16 jetons de moins.
- **Les LoRA atteignent chaque module où la référence les applique** : sur Z-Image, les modules
  extérieurs (plongements des patchs et de la légende, plongement du temps, dernière couche), sur
  Krea 2, le plongement et la modulation du temps, qui étaient importés puis ignorés. Une LoRA qui
  vise un module que le moteur n’applique pas est refusée avant tout calcul, avec la raison.
- **Les éditions de Qwen-Image-2.1 gardent la transparence d’une référence**, comme diffusers : le
  VAE lit l’image avec son alpha, seule la copie que voit l’encodeur est posée sur du blanc.

### Plus solide

- **Un rendu raté n’est plus livré.** Si un rendu sort avec des valeurs non finies (une image
  noire), l’app le dit et ne garde rien, au lieu de l’ajouter à l’historique comme réussi ; dans un lot, seule
  cette image est écartée, les autres sont livrées. Rien de
  non fini ne passe plus d’un rendu au suivant : le cache de rendu ne garde ni ne relit une telle
  valeur, et une édition Qwen-Image-2.1 ne garde ses clés et valeurs d’attention que derrière un
  premier pas fini (une seule valeur fautive y noircissait toutes les éditions suivantes de la même
  image pour la session) ; une passe du VAE que le GPU refuse est signalée au lieu d’être ignorée.
  `silicontrol` le rend en `"error"` avec le code `non_finite_image`, et le verdict de `wait` (et la
  ligne `end` de `follow`) porte désormais les `"warnings"` du moteur.
- **Des formats par modèle** : Qwen-Image-2.1 veut des côtés multiples de 32, Anima au plus 2048 px ;
  l’un et l’autre sont refusés avant tout calcul, et le champ de taille dit la règle du modèle choisi.
- **Le cache de rendu ne dure qu’une session** : vidé au lancement et à la fermeture, il ne compte
  plus dans la place occupée de la fenêtre Modèles.
- **Importer ne télécharge jamais** : une LoRA ou un fine-tune dont le modèle n’est pas installé est
  refusé, et l’app dit quel modèle installer d’abord ; les vraies erreurs (un disque plein) ne sont
  plus avalées.
- **Les fichiers hostiles sont refusés** : une LoRA dont le motif d’alpha ferait revenir le filtre en
  arrière sans fin, des alphas ou des forces non finis, un rang 0, un bloc GGUF Q8_0 à l’échelle non
  finie.
- **Le besoin de mémoire compte ce qui lui échappait** : la mémoire de travail des poids int8
  tournés (la Compact de Krea 2 dépassait de 7 Mo à l’étage du texte), les jetons complétés de
  Z-Image. Un long prompt de Krea 2, au-delà de 170 jetons environ, ne s’arrête plus sur « arena
  exhausted ».
- **L’attention sans partage par têtes est découpée par requêtes** là où elle dépasserait la limite
  des matrices du GPU (Z-Image en 1024×1536 sur un Mac dont la carte éteint le partage).
- Le noyau d’attention flash calcule en mathématiques sûres et perd deux branches jamais utilisées
  qui pouvaient mal lire une clé ; les produits int8 et Q8_0 n’écrivent plus au-delà des colonnes du
  GPU ; un registre de téléchargement abîmé est ignoré ; la file attend la fin d’un agrandissement ou
  d’une planche d’exploration ; les requêtes de `silicontrol` ont une échéance.

### Interface

- **Une LoRA prend le nom de son fichier** : une LoRA importée s’appelle comme son fichier, et non
  plus du nom écrit dans ses métadonnées, souvent celui que l’outil d’entraînement met par défaut
  (« my first lora v1 copy copy »). Le nom donné par son auteur, et les mots déclencheurs quand le
  fichier les donne sans ambiguïté, s’affichent dans une infobulle sur la LoRA, dans le rack et la
  fenêtre Modèles. Les LoRA déjà importées gardent leur nom.
- La feuille de licence de Krea 2 montre la licence entière ; filets et fonds un peu plus marqués,
  texte secondaire là où il informe, un seul symbole d’export ; la fenêtre Réglages s’ouvre centrée ;
  la phrase de la fenêtre d’import est plus courte, la barre latérale du Finder garde sa largeur.
- Pour les développeurs : Siliconed livre une app, pas une bibliothèque. Le produit bibliothèque et
  la documentation de son API s’en vont ; `swift build` construit l’app et `silicontrol`.

Les temps sont mesurés sur un MacBook Pro M1 Pro de 16 Go.

## 0.11

- **Agrandir ×4** (le bouton sous l’image, son menu contextuel, le menu Image) : la super-résolution de
  macOS, le genre de réseau qu’utilise Pixelmator. Elle ne voit que l’image — aucun prompt —, elle
  affine donc bords, cheveux et textures sans rien ajouter : 1024 × 1024 devient 4096 × 4096 en une ou
  deux secondes, à côté de l’original, qui reste. Le modèle est celui d’Apple : macOS le télécharge une
  fois, après l’avoir demandé. Demande macOS 26 ; `silicontrol enlarge i7` fait de même.
- **Le rideau compare une image et son agrandissement**, et deux images marquées de mêmes
  proportions ; **le zoom va vers le curseur**, sur le canevas et sous le rideau, pour glisser la
  ligne sur un détail.
- **Coller une image** avec ⌘V (hors du prompt) : copiée dans Procreate, Photoshop, Aperçu ou le
  Finder, elle va là où un dépôt sur la case Images l’aurait mise — une image à éditer, ou un sujet à
  nommer.
- **Les LoRA à plat** : la pile est juste sous le modèle ; « Ajouter » est un menu des LoRA du
  modèle ; chacune montre le curseur de sa force, son chiffre (double-clic : retour à 0,8) et un
  bouton pour la retirer — plus de popover à ouvrir et refermer.
- **Explorer est à côté de Générer** : le même geste, beaucoup de petites images au lieu d’une.
- **Le rack en dit plus, à moins d’endroits** : chaque case montre ce qu’a pris son étage dès qu’il
  finit ; le survol du nom d’un étage dit ce qu’il fait (encodeur de texte, DiT, VAE…) ; la mémoire
  qu’il faut à un rendu est dite une fois, sous le rack ; ce qui grise Générer (« Écrivez un
  prompt »…) est dit au-dessus.
- **La file défile** au-delà de quelques rendus et montre en tête celui qui tourne : son image k/N
  dans un lot, le temps restant, un arrêt qui laisse le reste continuer. Le diagnostic quitte la
  barre d’outils (Réglages et le menu Aide le gardent).

### Corrigé

- Un plantage en marquant des images à comparer, surtout avec une grande image encore en lecture.
- Les métadonnées PNG écrivent toujours `CFG scale: 1` : le « Remix » de Civitai ne part plus de
  son échelle par défaut, qui brûlait l’image.
- L’icône du Dock ne rebondit plus quand la file se vide.

## 0.10.2

- **Une fenêtre Réglages** (Siliconed → Réglages…, ⌘,) remplace les interrupteurs du menu de l’app :
  le mode développeur, Expérimental (Sujets nommés, Forces de LoRA négatives), le rideau ou le côte à
  côte des comparaisons, la cartographie de ce Mac, la commande silicontrol (installée ou non, et où)
  et le dossier des modèles, montré dans le Finder ; chacun avec une phrase qui dit ce qu’il fait.
- **Forces de LoRA négatives** (Réglages → Expérimental) : les curseurs des LoRA vont
  de −1,5 à 1,5, dans le panneau et dans l’exploration. Une force négative éloigne l’image de ce que
  la LoRA a appris : c’est fait pour les LoRA « curseur » (âge, détail…), entraînées pour servir de
  −x à +x ; sur une LoRA ordinaire, elle abîme surtout l’image, d’où l’interrupteur. Éteint, une
  valeur négative est refusée, avec ce qu’il faut allumer. `silicontrol add --lora nom:-0.5` suit le
  même interrupteur.
- **Un axe « solveur » dans l’exploration** (mode développeur) : Euler, Euler a, DPM++ 2M et UniPC
  côte à côte, même graine, mêmes pas ; `silicontrol grid --x solver=euler,dpmpp-2m` fait de même. Le
  sous-titre de la planche nomme le solveur et le calendrier ComfyUI quand ce ne sont pas ceux par
  défaut.

### Corrigé

- **Les forces de LoRA tapées avec un point dans l’exploration** (`0.4, 0.8`) ne se lisaient pas sur un
  Mac réglé dans une langue qui écrit les décimales avec une virgule, et « Explorer » restait grisé.
  Les deux écritures se lisent.

## 0.10.1

- **Les images d’Anima créditent Anima sur Civitai.** Déposez un rendu d’Anima sur Civitai, il renvoie
  à la page du modèle, comme le faisaient déjà ceux de Z-Image et de Qwen-Image-2.1 : le PNG nomme
  Anima Turbo v1.1 (la page de circlestone_labs elle-même), dont le fichier est à l’octet près celui
  que l’app installe. Compact et Légère créditent la même page.

## 0.10

### Un troisième modèle : Anima Turbo v1.1

- **[Anima](https://huggingface.co/circlestone-labs/Anima) Turbo v1.1**, de CircleStone Labs et
  Comfy Org, rejoint Z-Image Turbo et Qwen-Image-2.1 dans l’app, sans le mode développeur. Un DiT de
  2 milliards de paramètres (Cosmos-Predict2) qui lit le prompt avec Qwen3-0.6B et un adaptateur, et
  décode avec le VAE de Qwen-Image. Il fait de l’illustration, de la peinture et de l’anime ; **pas
  de photoréalisme**, par choix de son éditeur. Il connaît les artistes par leur nom, écrit précédé
  d’un `@` (`@nom`), comme le dit sa fiche.
- **Sa recette** : 8 évaluations, CFG 1. Texte vers image, image vers image, LoRA (formats kohya et
  ComfyUI), les formats rectangulaires, les quatre solveurs en mode développeur ; ni édition par
  instruction ni Détail : sur ce modèle, il fait des blocs en mosaïque, ou rien de visible.
- **Les temps** : sur un M1 Pro de 16 Go, Standard, graine 42, 8 évaluations, 512² en 12,1 s, 1024² en
  43,7 s, 1024×1536 en 75,6 s.
- **Standard, Compact ou Légère** : 5,65 Go, 4,10 Go (le DiT en GGUF Q8_0) ou 3,31 Go (le DiT en
  GGUF Q4_K_M), les DiT tels que vanes430 les publie. L’encodeur de texte reste celui de l’éditeur,
  en bf16, dans les trois : aucune version 8 bits n’en est publiée.
- **Vérifié contre la référence**, étage par étage : à 1024², la sortie du débruiteur est à
  1,43·10⁻⁵ d’un calcul fp64 de la même évaluation, la référence fp32 à 1,47·10⁻⁵ ; le VAE plus près
  du fp64 que la référence ; une LoRA contre la fusion de ComfyUI elle-même.
- **Licence** : CircleStone Labs Non-Commercial pour le modèle, dérivé de Cosmos-Predict2 de NVIDIA
  (NVIDIA Open Model License). **Les images qu’il produit sont utilisables commercialement**, comme
  le dit la fiche de son éditeur. L’app montre la licence avant le premier octet téléchargé.

### Qwen-Image-2.1 : la recette telle que publiée

- **Tous les pas en pleine taille.** Jusqu’ici, une génération 1024² faisait ses deux premiers pas
  en demi-taille, un raccourci à nous : il disparaît, l’image est les 8 pas publiés de la Turbo et rien
  d’autre. Un 1024² prend 134 s dans l’app (142 s en ligne de commande) au lieu d’environ 120 s sur un M1 Pro 16 Go ;
  1024×1536 232 s au lieu de 190 s. Les éditions ne changent pas : elles n’ont jamais pris de pas en demi-taille.
- **Le calendrier de ComfyUI, pour comparer** (mode développeur) : un interrupteur « ComfyUI
  schedule » parcourt les niveaux de bruit que ComfyUI emploie pour ce modèle — ceux du modèle de
  base, pas ceux de la Turbo —, même graine, mêmes pas. `silicontrol add --schedule comfyui` fait de même.

### Corrigé

- **Un artiste écrit `@nom` dans un prompt d'Anima** était refusé par `silicontrol` quand les sujets nommés
  étaient activés (« No subject is called @nom ») : un modèle qui ne lit pas d'images garde maintenant son
  `@` comme du texte, comme le rack le faisait déjà.
- **Le temps de l'encodeur de texte** dans le rack pouvait afficher « ≈ 0,00 s » après un prompt relu du
  cache de rendu ; seul un prompt vraiment encodé l'apprend désormais.
- **Le temps restant** comptait le rendu en cours pour rien jusqu'à son premier pas complet : l'allure
  apprise pour ce modèle et ce format prend maintenant le relais.
- **La graine du rack** restait sur une ancienne graine fixe après un rendu de `silicontrol` à graine
  tirée au hasard ; elle dit maintenant « Au hasard ».

## 0.9

### « Signaler ma configuration » mesure maintenant la puce

- **Le diagnostic ne rend plus de modèle.** En une quinzaine de secondes, sans aucun modèle, il
  cartographie ce que calcule la puce de votre Mac : les produits de matrices des blocs des modèles sur
  le GPU, sur l’unité matricielle du CPU et sur les deux à la fois, les produits en fp16 et en bf16,
  l’attention par les trois noyaux du moteur, l’élargissement des poids sur le CPU et sur le GPU —
  chaque résultat vérifié contre le résultat exact, calculé en double précision. Le rapport JSON dit
  ce que la puce calcule, et si elle le calcule juste.
- **Corrigé : avec l’installation Compact, le diagnostic disait toujours « diffère de la
  référence ».** Il comparait la sortie des poids 8 bits à la référence en pleine précision : les poids
  différaient, pas la puce.

### Le moteur suit la cartographie

- **Une fois qu’elle a tourné, Siliconed utilise ce qu’elle a mesuré, dès le lancement suivant :** le
  GPU et l’unité matricielle du CPU ensemble sur les grands produits, et dans quelle proportion ; les
  têtes de l’attention partagées entre le GPU et le CPU ; le noyau d’attention maison — chacun
  seulement s’il est plus rapide sur ce Mac, au-delà du bruit de la mesure elle-même, et seulement
  s’il a calculé juste. Tant que vous ne la lancez pas, rien ne change. La feuille dit ce que ce Mac
  utilise, et si c’est maintenant ou au prochain lancement.
- Après une mise à jour de macOS ou de Siliconed, la cartographie est mise de côté jusqu’à ce que vous
  la relanciez.
- Avec une cartographie, la même graine peut donner des bits légèrement différents de ceux sans ; le
  même Mac avec la même cartographie redonne les mêmes bits.

## 0.8.2

### Corrigé : Z-Image Turbo suit sa recette

- **8 pas font maintenant 8 évaluations en pleine taille, comme le dit la fiche du modèle.** Jusqu’à
  la 0.8.1, Siliconed en faisait 7 (il suivait un ancien calendrier de diffusers dont le dernier pas
  ne bougeait rien), et à 1024² il calculait les deux premières à demi-taille. Les deux sont
  corrigés ; revérifié contre diffusers, étage par étage. Les images sortent plus propres, avec des
  détails plus fins.
- **Z-Image Turbo 1024² prend maintenant 113–119 s** (118–120 s en Légère), 512² ~34 s. Les
  temps publiés jusqu’à la 0.8.1 (82–85 s à 1024²) valaient pour le calendrier raccourci ; les chiffres
  de Siliconed dans le README sont remesurés ; sa comparaison avec Draw Things oppose désormais
  8 évaluations à 8, ceux de Draw Things étant ceux mesurés le 13/10/2026.
- Une image Z-Image faite avec la 0.8.1 ou avant ne ressort plus au bit ; à version égale et sur le
  même Mac, les mêmes bits restent garantis. Qwen-Image-2.1 ne change pas.

Les temps sont mesurés sur un MacBook Pro M1 Pro de 16 Go.

## 0.8.1

### Corrigé

- **Les dernières rangées du rack reprennent le clic.** Juste au-dessus du pied de la colonne, la
  rangée des LoRA, **+ LoRA** et **Importer…** étaient dessinés mais ne répondaient pas tant qu’on ne
  faisait pas défiler la colonne. Le pied est désormais sous le rack, plus par-dessus.

### Des métadonnées PNG que Civitai lit

- **Déposez une image sur Civitai, ses réglages s’affichent.** À côté de ses propres clés, chaque PNG
  porte désormais le texte que Civitai lit : le prompt avec une balise `<lora:nom:poids>` par LoRA,
  puis les pas, le solveur, la graine, la taille et le modèle. Les rendus de Z-Image Turbo et de
  Qwen-Image-2.1 créditent leur page Civitai sans rien saisir.
- **Les LoRA sont créditées aussi**, par le sha256 du fichier tel qu’il a été publié, gardé à
  l’import. Une LoRA importée avec une version antérieure est nommée sans être créditée : la
  réimporter suffit.

## 0.8

### Rechercher les mises à jour

- **Dans le menu de l’app, à la demande seulement.** Siliconed demande à GitHub sa dernière version
  et la compare à celle qui tourne ; s’il en existe une plus récente, il ouvre sa page. Rien n’est
  vérifié en arrière-plan, rien n’est installé à votre place.

### Solveurs (mode développeur)

- **Euler ancestral, DPM++ 2M et UniPC**, en plus d’Euler, sur Z-Image Turbo et Qwen-Image-2.1 : les
  mêmes pas, les mêmes σ, une autre marche entre eux. Chacun est vérifié contre le scheduler de
  diffusers du même nom. Euler, par défaut, donne les mêmes images qu’avant, au bit près.
- **Une autre image, le même temps.** UniPC peut recomposer une image de Qwen-Image-2.1 ; le solveur
  ancestral peut aplatir un fond. Les éditions gardent l’image 1 sous les quatre. Aperçus et
  esquisses montrent l’estimation propre à chaque solveur. Dans le rack, la légende de l’historique,
  le PNG et `silicontrol add|grid --solver`.

### Les chiffres

- **Remesurés par l’app**, chaque rendu mis en file par `silicontrol` : Z-Image Turbo 1024² en 82 à
  85 s, Qwen-Image-2.1 en 118 s, une édition à une image en 212 s, à deux en 285 s ; 0 page
  swappée. Le README les pose à côté du moteur de Draw Things sur le même Mac. *Note (0.8.2) : Z-Image faisait 7 des 8 évaluations de sa recette jusqu’à la 0.8.1 ; ces temps de Z-Image valent pour 7 (voir la 0.8.2).*

Temps et mémoire mesurés sur un MacBook Pro M1 Pro de 16 Go.

## 0.7.1

La 0.7 n’a jamais été publiée : la 0.7.1 la porte, avec le calcul de la mémoire rendu exact dans
les cas qu’il manquait.

### Mémoire : un budget fixe

- **Siliconed ne prend jamais plus que son budget** : les trois quarts de la mémoire du Mac moins
  2 Go (10 Go sur un Mac de 16 Go, 4 sur un Mac de 8). Il ne lit plus l’occupation du Mac : le même
  rendu sur le même Mac reçoit toujours la même réponse, quoi qu’il y ait d’autre d’ouvert. Ce que
  les autres applications occupent leur appartient.
- **Connu avant le premier pas.** Chaque rendu calcule la mémoire qu’il lui faut d’après son format,
  son prompt, ses images et ses LoRA, prend le plan le plus rapide qui tient dans le budget, et
  compare son propre pic à ce chiffre. Plus rien ne change de plan en cours de route. Ce chiffre est
  une borne haute : un long prompt sur Qwen-Image-2.1, un lot de plusieurs images et la mémoire de
  l’app elle-même sont comptés, et un rendu dont le besoin ne se calcule pas est refusé plutôt que
  lancé à l’aveugle.
- **Grisé d’avance.** Un format ou un modèle au-delà du budget de ce Mac est grisé avant le clic,
  avec le Mac qu’il demanderait : « demande un Mac de 24 Go ».
- **Les lots de Qwen-Image-2.1** ne gardent plus deux copies du modèle à la fois.
- Mêmes images, au bit près. Mesuré sur le M1 Pro : Z-Image Turbo en 1024² en 81 s,
  Qwen-Image-2.1 en 1024² en 116 s ; la plus grande édition (1024×1536, trois images) culmine à
  3,2 Go. *Note (0.8.2) : Z-Image faisait 7 des 8 évaluations de sa recette jusqu’à la 0.8.1 ; ces temps de Z-Image valent pour 7 (voir la 0.8.2).*
- Le rapport de diagnostic (schéma 4) donne le budget, le besoin de chaque étage et le pic mesuré en
  face.

### Sujets nommés (Expérimental)

- **Rien de gardé.** Les sujets vivent désormais en mémoire seulement, comme les images de la
  session : rien n’est écrit sur le disque, ils partent quand l’app se ferme. Un dossier de sujets
  écrit par la 0.6 est effacé au lancement.
- **Images ou Sujets.** La boîte au-dessus du prompt tient soit les images d’une édition (1 à 3),
  soit vos sujets (autant que vous voulez, le prompt en citant 3 au plus) — l’un ou l’autre, jamais
  les deux.
- **Le nom n’atteint jamais le modèle.** « @alice » devient « la personne de l’image 1 » : un nom lu
  comme du contenu donnait Alice au pays des merveilles.

Les temps et la mémoire sont mesurés sur un MacBook Pro M1 Pro de 16 Go.

## 0.6

### Une seule boîte Images, au-dessus du prompt

- **Les images d’abord.** Sur Qwen-Image-2.1, la boîte qui tient les images à éditer s’appelle
  désormais Images et se place au-dessus du prompt : on pose l’image, puis on dit ce qu’on en fait.
  Ses fils passent à côté du prompt jusqu’aux encodeurs qui les lisent.
- **Un seul budget, compté une fois.** Avec les sujets nommés (Expérimental), les sujets vivent dans
  la même boîte, sous les images de l’édition : pour le modèle, un sujet cité est une image de plus.
  Le titre de la boîte compte les deux face aux 3 images du modèle, et passe au rouge au-delà.

### Mémoire

- **Un Mac au repos ne refuse plus Qwen-Image-2.1 en 1024².** Une génération simple se voyait
  compter la mémoire d’une édition à 3 images, et la marge de sécurité ignorait ce que macOS libère
  en compressant la mémoire des autres apps. Désormais un rendu compte le pic mesuré pour son propre
  nombre d’images, et la marge tient compte de cette compression : sur le Mac du signalement, de
  2,9 à 4,5 Go disponibles pour le même bureau. La règle du zéro swap ne change pas : tout reste
  mesuré au pire cas.

### Sujets nommés (Expérimental)

- **Comparer avec le sujet.** « @ana en western comic » garde le cadrage de la photo, comme une
  édition : le rideau sous l’image compare maintenant le résultat avec son image 1, qu’elle vienne de
  la boîte Images ou d’un sujet (son cadre, tel qu’il a été envoyé).

### Sous le capot

- Des noyaux et des réglages dépassés sont retirés (un noyau d’attention scalaire, un mode en demi-
  précision) : une seule version de chaque calcul vit, celle qui est vérifiée. Rien ne change dans
  les images.

Temps et mémoire mesurés sur un MacBook Pro M1 Pro de 16 Go.

## 0.5

### Qwen-Image-2.1 est désormais le Turbo officiel de Qwen

- **Un seul modèle, de son éditeur.** Qwen-Image-2.1 fait maintenant tourner le modèle distillé
  de Qwen lui-même, [Qwen-Image-2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo).
  Jusqu'à la 0.4, l'app faisait tourner le modèle de base sous la LoRA turbo d'un tiers (celle de
  Viggle) ; cette LoRA et le modèle de base disparaissent. Texte vers image, édition par
  instruction avec 1 à 3 images et vos propres LoRA marchent comme avant.
- **8 pas, sur le calendrier que Qwen publie.** Le nombre de pas est fixé à 8 : le mode à 9 pas
  disparaît, et tout autre nombre est refusé.
- **La Compact et la Légère suivent.** La Compact prend le Turbo 8 bits (int8 convrot) de
  Comfy-Org, la Légère le Turbo GGUF Q4_K_M d'unsloth ; l'encodeur de texte 8 bits de la Compact
  ne change pas. Sur le disque : 31,2 Go en Standard, 17,3 Go en Compact, 14,2 Go en Légère
  (33,2, 19,4 et 16,2 Go avant : la LoRA turbo n'est plus stockée).
- **Une installation existante est reconnue.** La fenêtre Modèles propose de « Finir
  l’installation… » : l'ancien transformer et les petits fichiers sont effacés, ceux du Turbo
  sont téléchargés dans la même version (Standard, Compact ou Légère). L'encodeur de texte est
  gardé : celui du Turbo est celui du modèle de base, au bit près, il ne se retélécharge donc pas.
  Les fine-tunes de Qwen-Image-2.1 importés pour le modèle de base ne peuvent plus rendre et sont
  effacés.
- **Même licence** : Qwen Research, non commerciale — le Turbo porte le texte du modèle de base.
- **Vérifié comme le reste.** Chaque étage est comparé à l'implémentation de référence de Qwen ;
  le moteur reste à 3,0·10⁻⁶ du calcul exact (fp64).

### Plus rapide que la 0.4 pour une image, plus lent pour une édition

Le Turbo prend 8 pas là où la LoRA tierce en prenait 6. Nous l'avons choisi quand même : c'est la
qualité que Qwen publie et vérifie, sans pièce tierce entre les deux qui pourrait changer ou
disparaître. Puis nous avons rendu ses pas moins chers, sans baisser la précision : tout est
toujours calculé en fp32 et vérifié contre le calcul exact.

- **Les deux premiers pas à demi-taille.** À partir de 1024², une génération calcule ses deux
  premiers pas en 512², puis agrandit, comme Z-Image le fait déjà. L'image change (la même graine
  donne une autre composition) mais reste propre. Pas sous une LoRA ni Détail, ni en édition.
- **L'attention partagée entre le GPU et le CPU.** Dans chaque couche, 13 des 32 têtes d'attention
  vont à l'unité matricielle du CPU pendant que le GPU calcule les autres.
- **De plus petits gains**, aux mêmes bits : le modèle est lu d'un seul flux, et des normalisations
  sont fusionnées.

Sur le Mac de référence :

- génération 1024² : ~120 s (~134 s en 0.4, ~160 s pour le Turbo sans ces gains) ;
- une édition avec 1 référence : ~210 s (~190 s), avec 2 références ~285 s ;
- le pire cas, 1024×1536 avec 3 références : ~515 s, 4,7 Go de mémoire au pic, sans aucun swap ;
- la Légère prend le même temps que la Standard.

### Installation

- **Plus rapide, et plus légère en mémoire.** La préparation d'un modèle téléchargé prend maintenant
  quelques secondes au lieu de plusieurs minutes, et le fichier suivant se télécharge pendant que le
  précédent se prépare. Sur une connexion rapide (85 Mo/s), Qwen-Image-2.1 s'installe en ~6 min 30 en
  Standard (~8 min en 0.4), ~3 min 30 en Compact (~5 min 30) et ~3 min en Légère (~4 min) : c'est
  désormais le réseau qui fixe la durée. Le modèle installé est le même, à l'octet près.
- **Pas de swap pendant l'installation.** Le pic de mémoire passe de 4,6 Go à 2,2–2,5 Go, et les
  fichiers fraîchement téléchargés ne poussent plus le reste du Mac hors de la mémoire : une
  installation qui pouvait swapper sur un Mac chargé ne le fait plus.

### Lots

- **Les lots ne swappent plus.** Chaque image d'un lot reconstruisait le modèle, et sur un Mac
  chargé un lot pouvait finir par swapper. Désormais toutes les images se calculent avec le même
  modèle, puis toutes se décodent : les mêmes images, sans swap, sur Z-Image et Qwen-Image-2.1.
- **Y compris avec votre LoRA.** Sur Qwen-Image-2.1, un lot avec une LoRA à vous garde le
  modèle, LoRA appliquée, d'une image à l'autre.

Temps mesurés sur un MacBook Pro M1 Pro, 16 Go.

## 0.4

### Installation

- **Standard, Compact ou Légère.** Z-Image Turbo et Qwen-Image-2.1 s'installent avec les poids de
  l'éditeur (Standard), avec des poids 8 bits publiés par des tiers pour le transformer et
  l'encodeur de texte (Compact : 11,7 Go au lieu de 20,4 pour Z-Image, 19,4 Go au lieu de 33,2 pour
  Qwen-Image-2.1), ou avec le transformer en 4 à 6 bits (GGUF Q4_K_M) et l'encodeur de texte de la
  Compact (Légère : 9,5 Go et 16,2 Go). La Légère est présélectionnée sur un Mac de 8 Go de mémoire.
  La version installée continue de rendre jusqu'à ce que la nouvelle soit complète.
- **Des téléchargements qui reprennent.** Les gros fichiers arrivent par morceaux, plusieurs à la
  fois ; un morceau qui cale est redemandé, et un téléchargement coupé reprend là où il s'était
  arrêté. Chaque fichier reste vérifié par sha256.
- **Signée et notariée.** L'app et l'image disque sont signées avec un Developer ID et notariées par
  Apple : elles s'ouvrent d'un double clic.

### Édition

- **Éditer depuis n'importe où.** Clic droit sur une image de l'historique, « Éditer avec
  Qwen-Image-2.1 », même quand le rack est réglé sur un modèle qui n'édite pas : le rack passe à
  l'éditeur et l'image devient l'image 1. Une vignette de l'historique glissée sur la boîte Éditer
  devient une référence.
- **Rideau original / éditée.** Une image éditée a un bouton qui la pose sur son original, avec une
  ligne à faire glisser pour voir exactement ce qui a changé. Échap le quitte.

### Images

- **Détail à 1024².** « Détail : Normal · Plus · Maximum » donne maintenant un résultat propre à
  1024² aussi, sur Z-Image et Qwen-Image-2.1 : sa force suit la taille de l'image, et il ne laisse
  plus de texture granuleuse en haute résolution.
- **Les variations suivent « Images ».** Les variations subtiles ou marquées d'une image en font
  autant que le champ « Images » du rack (1 par défaut), au lieu de toujours quatre.

### Exploration

- **Le modèle se choisit dans le panneau.** Le panneau d'exploration a son propre menu « Modèle ».
- **Une seule ligne d'état.** Le panneau dit où il en est en une ligne : « Esquisse à n pas sur N »,
  ou « Images finies, N pas » pour Qwen-Image-2.1, qui explore désormais en images finies (ses
  premières esquisses étaient floues).

### Modèles importés

- **Un 8 bits reste 8 bits.** Un fine-tune importé en 8 bits — fp8, int8, GGUF Q8_0 ou int8
  convrot — est gardé en 8 bits sur le disque, environ la moitié du fichier 16 bits (Z-Image :
  6,2 Go au lieu de 12,3 Go). Le calcul reste en fp32, et chaque poids est vérifié au bit près contre
  la conversion de l'éditeur du fichier. L'app importe les `.gguf` comme les `.safetensors`.
- **Le GGUF jusqu'à 4 bits.** Un fine-tune `.gguf` en Q4_0 à Q6_K est gardé tel que publié, ses blocs
  copiés entiers (Z-Image : environ 5 Go en Q4_K_M au lieu de 12,3 Go). Les fichiers sous 4 bits, et
  les fichiers 4 bits hors GGUF, sont refusés, avec la raison.

### Vitesse et mémoire

- **Z-Image est plus rapide à 1024²** : environ 82 s au lieu d'environ 107 s, et 153 s au lieu de
  168 s à 1024×1536, toujours sans aucun swap. *Note (0.8.2) : Z-Image faisait 7 des 8 évaluations de sa recette jusqu’à la 0.8.1 ; ces temps de Z-Image valent pour 7 (voir la 0.8.2).*
- **Un contrôle de mémoire sur l'état réel de la machine** : avant chaque rendu, l'app lit la mémoire
  qu'elle peut vraiment avoir à ce moment-là (pas seulement le total du Mac) et refuse, chiffres à
  l'appui, un rendu qui ne tiendrait pas — au lieu de le laisser swapper. Si la mémoire vient à
  manquer pendant un rendu, le moteur passe à un plan plus économe : la même image, un peu plus
  lentement, plutôt que de swapper.

### Langues

- **Allemand, espagnol et italien**, en plus de l'anglais et du français : l'app suit la langue du
  système.

Temps mesurés sur un MacBook Pro M1 Pro, 16 Go.
