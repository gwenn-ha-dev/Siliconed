// The help's pages of the contract: the overview, what holds for every command, following a render, the errors, the recipes.

extension RemoteControlHelp {
    /// What `silicontrol help` alone prints: every command in one screen.
    static let overview = Page(en: """
    silicontrol — drive Siliconed (the image generation app) from a terminal

    Siliconed is a macOS app that keeps ONE queue of renders and a history of images. These
    commands talk to the running app: what they add appears in its window, and what the mouse
    starts, they see. Only one app computes, so there are never two renders at once.
    The app is launched automatically if it is not running (any command but help does it).

    GETTING STARTED
      silicontrol open                         launches the app if needed and waits until it answers (≤ 30 s)
      silicontrol models                       what is installed: ids, formats, LoRAs, editing
      silicontrol add --wait --out out "a 30 year old woman posing in a library"
                                               one image, blocking; the line "type": "image" gives its "path"

    THE CONTRACT (details: help contract)
      stdout = JSON lines, one per line. The LAST one carries "ok": true|false.
      The lines before it (add --wait, grid --wait, wait, follow) carry "type".
      A failure: "error" (stable code, see help errors), "message", often "hint" (what to do).
      Exit: 0 ok · 1 ok:false · 2 usage · 3 the app cannot be reached.
      Exception: help answers {"ok": true, "help": "<text>"} and the client prints the text.
      t3 = a job (one request for one or more images) · i7 = an image of the history · g2 = a grid · g2c3 = its cell.

    THE COMMANDS (details: help <command>, or <command> --help)
      open                                     launches the app and waits until it answers
      models                                   installed models, formats, LoRAs, default steps
      install ID [--float|--int8]              shows a model's license and size in the app, to accept there
      install writer [--float|--int8]          the same for the writer's language model alone, without its image model
      import FILE.safetensors…                 brings a model or a LoRA, as published, into the library
      measure [options] [-- add options]       times and peak memory of a series of renders → a TSV and its summary
      add [options] "<prompt>" [format] [seed] puts a request in the queue → its job (t3)
      grid --x AXIS [--y AXIS] [options] "<prompt>" …
                                               an XY grid: one job per cell, a series of the history → its grid (g2)
      wait [t3 …] [--out D]                    blocks until done; writes the PNGs into D
      wait g2 [--out D]                        blocks until a grid's last cell; with --out, its sheet written there too
      status                                   what runs, what waits, the time left
      follow                                   live events until the queue is empty
      trace                                    what the last render's stages executed, against the least it could take; under Debug Live, where each unit's seconds went
      ceilings                                 the last render's operations, each timed alone on this Mac: the least each can take
      witness                                  one of them timed again right after the render: has this Mac slowed?
      cancel [t3 …]                            stops the running render, or removes jobs
      clear                                    empties the queue and stops the running render
      set beta [OPTION on|off]                 the Beta options of Settings, as a click; alone, reads them
      set neural-engine [on|off]               diagnosis: off forbids the Neural Engine until the app quits; alone, reads it
      set save-images [FOLDER|off]             Save Every Image To… of Settings: each new image as a PNG there; alone, reads it
      set updates [on|off]                     Check at Launch of Settings: each launch asks GitHub for the latest version; alone, reads it
      set memory [GB|default]                  Memory Limit of Settings › Macs: the most a render holds (B); alone, reads it
      set preview [on|off]                     Preview every step, in the line's steps: the image taking shape after each step; alone, reads it
      set debug-live [on|off]                  the next renders record their trace, for « trace »; no switch in the window; alone, reads it
      set short-prompts [on|off]               Write Out Short Prompts: a model that needs a detailed prompt has a short one written out first
      set assistant [on|off]                   Assistant of Settings: the prompt of ⌘K, for what you want in plain words; alone, reads it
      set text-encoder [FILE]                  the file the window's model reads its text encoder from, any mix renders; alone, reads it
      set dit [FILE]                           the same for its DiT
      set vae [FILE]                           the same for its VAE
      set model [ID]                           the line's model; alone, reads it, as each of these
      set steps [N|default]                    the line's steps
      set guidance [N|default]                 its guidance, on a model that guides
      set size [WxH|3:4@2K]                    its size
      set seed [N|random|same]                 its seed: one kept, or one drawn
      set images [N]                           how many images
      set solver [NAME]                        its solver
      set lora [NAME STRENGTH|on|off|remove]   a LoRA of its stack, added if it is not there
      compiled [erase]                         what Core AI compiled for this Mac weighs; erase: erases it, as Settings › Macs does
      history [N]                              the session's images (most recent first)
      save i7 [i8 …] DEST [--format F]         writes images (.png/.jpg/.heic), videos (.mp4/.mov), their sound (.wav/.m4a), or a folder
      vary i7 subtle|strong [--batch N]        variations of an image (same settings, same seed)
      enlarge i7 [--download]                  the image ×4, by macOS's super-resolution → its image (i8)
      enlarge i7|FILE --detailed [--factor N] [--creativity N]   by Kandinsky ImageSR 2.0, in the queue → its job (t5)
      ask "<what you want>" [--image IMAGE]    the assistant: the model, its settings and the prompt set in the line, the next steps said
      rewrite "<text>" [--for ID]              the writer: a prompt rewritten for a model → its text
      describe <image|i7> [--for ID]           the writer: an image told as a prompt → its text
      instructions [rewrite|describe|edit|assistant [request|screen|plan|prompt]] [--for ID] [--set "<text>" | --file PATH | --restore]
                                               what the writer is told, for each model, and the assistant's preferences
      lora note "<name>" "<phrase>"            what a LoRA does, told to the assistant beside its name
      start-image [<image|i7>] [--strength S] · start-image --remove
                                               the starting image (img2img): an image of the line, and its strength
      lab · lab add|role|remove …              the window's line: its text and its images, a role each
      lab text "<text>" · lab generate         its text as typed, and a click on its « Generate »
      subjects · subjects add IMAGE … · subjects remove NAME
                                               the named subjects a prompt cites as @name (help subjects)
      settings [PANE]                          opens Settings on a pane
      bracket KNOB · bracket close             a knob's ± clicked: its bubble open (solver, guidance, seed, dit, start, loras, lora NAME)
      bracket KNOB VALUES · bracket KNOB off   its values set without the bubble (guidance 2,3,4), or its axis taken away
      line fold|unfold|write|new|resume|back|model|loras|steps|size|seed
                                               the line's settings, in their panel (⌥⌘R) or gone, or one word's bubble; a new image, or back to the recipe
      preset · preset save|use|remove NAME     the line's presets: a model and its settings under a name
      preset rename NAME NEW · preset export NAME FILE · preset import FILE
      zoom in|out|fit|gallery                  View › Zoom In, Zoom Out, Zoom to Fit (⌘+ ⌘− ⌘0): the image, a series' cells, or further out the gallery
      information on|off                       Window › Information (⌘I): how the image was computed, stage by stage
      compare i7 i8 [i9 i10] | compare off     two to four images beside each other in the window, or back to one
      gesture click|move|drag|scroll|pinch|key|type|watch …
                                               a hand's gesture on a window, as events, and how the window kept up
      snapshot FILE.png [--window W] [--appearance light|dark]
                                               a window drawn by the app into a PNG (no screen capture, works over ssh)
      remove i7 [i8 …] · remove g2             Remove from Gallery, an image or a series · undo [--redo]: ⌘Z, ⇧⌘Z
      star i7 [i8 …] [--off] · star only|all   a star on images · the gallery's starred images alone, or every one
      again <i7|file.png> · reuse <i7|g2|t3|file.png>
                                               Render Again (Same Seed) · a new image begun with the recipe of an image, of a series, of a PNG of another day
      crop i7 --box X,Y,W,H | --ratio P:Q      Crop… → a new image (i8)
      sheet g2 FILE.png|DIR                    Export Sheet… (a series' images side by side, labelled, written there)
      install stop                             Stop the installation in progress
      uninstall ID [--stack S]|downloads|legacy [--yes]
                                               Uninstall / Remove a stack / Discard / Free… (files no longer read): without --yes, says what
                                               would go and the room freed
      macs [connect|disconnect NAME] · compute NAME|this
                                               the paired Macs and their state · Render › Compute On
      library [move DIR|home [--yes]|open DIR|local]
                                               where the models live: Move Library…, Move Back, Open, Use This Mac's
      help [topic]                             this reference

    NOTHING DEPENDS ON A CLICK, but pairing a Mac, accepting a license, « Lend This Mac » and « Forget »: those stay in the window.
    A command that removes or moves models acts only with --yes.

    EDITING: silicontrol add --model qwen-image-2.1 --ref photo.png --ref dog.png "put the dog of image 2 next to her"
      as many --ref as memory and the text encoder hold, in order; the first is image 1, the one edited (help edit)

    STARTING FROM AN IMAGE (img2img): silicontrol add --image photo.png --strength 0.65 "a lighthouse at dusk"
      Z-Image, Anima, Krea 2, MOSS-Image, Ideogram 4.6, FLUX.2 klein 4B and FLUX.2 klein 9B; 0 keeps the image, 1 ignores it (help start-image)

    OTHER PAGES: help edit · help errors · help recipes · help all (the whole reference at once)
    """, fr: """
    silicontrol — piloter Siliconed (l'app de génération d'images) depuis un terminal

    Siliconed est une app macOS qui tient UNE file de rendus et un historique d'images. Ces
    commandes parlent à l'app ouverte : ce qu'elles ajoutent apparaît dans sa fenêtre, ce que la
    souris lance, elles le voient. Une seule app calcule, il n'y a jamais deux rendus en même temps.
    L'app se lance toute seule si elle n'est pas ouverte (n'importe quelle commande sauf l'aide le fait).

    POUR COMMENCER
      silicontrol open                         lance l'app si besoin et attend qu'elle réponde (≤ 30 s)
      silicontrol models                       ce qui est installé : ids, formats, LoRA, édition
      silicontrol add --wait --out out "a 30 year old woman posing in a library"
                                               une image, bloquant ; la ligne "type": "image" donne son "path"

    LE CONTRAT (détails : help contract)
      stdout = des lignes JSON, une par ligne. La DERNIÈRE porte "ok": true|false.
      Les lignes d'avant (add --wait, grid --wait, wait, follow) portent "type".
      Échec : "error" (code stable, voir help errors), "message", souvent "hint" (quoi faire).
      Sortie : 0 ok · 1 ok:false · 2 usage · 3 l'app est injoignable.
      Exception : help répond {"ok": true, "help": "<texte>"} et le client imprime le texte.
      t3 = un travail (une demande d'une ou plusieurs images) · i7 = une image de l'historique · g2 = une grille · g2c3 = sa case.

    LES COMMANDES (détails : help <commande>, ou <commande> --help)
      open                                     lance l'app et attend qu'elle réponde
      models                                   modèles installés, formats, LoRA, pas par défaut
      install ID [--float|--int8]              montre dans l'app la licence et la place d'un modèle, à accepter là
      install writer [--float|--int8]          de même pour le modèle de langue du rédacteur seul, sans son modèle d'image
      import FICHIER.safetensors…              fait entrer dans la bibliothèque un modèle ou un LoRA, tel que publié
      measure [options] [-- options de add]    temps et pic mémoire d'une série de rendus → un TSV et son résumé
      add [options] "<prompt>" [format] [seed] met une demande en file → son travail (t3)
      grid --x AXE [--y AXE] [options] "<prompt>" …
                                               une grille XY : un travail par case, une série de l'historique → sa grille (g2)
      wait [t3 …] [--out D]                    bloque jusqu'à la fin ; écrit les PNG dans D
      wait g2 [--out D]                        bloque jusqu'à la dernière case d'une grille ; avec --out, y écrit aussi sa planche
      status                                   ce qui tourne, ce qui attend, le temps restant
      follow                                   les évènements en direct jusqu'à file vide
      trace                                    ce qu'ont exécuté les étages du dernier rendu, contre le moins que cela pouvait prendre ; sous Debug live, où sont allées les secondes de chaque unité
      ceilings                                 les opérations du dernier rendu, chacune chronométrée seule sur ce Mac : le moins qu'elle prend
      witness                                  l'une d'elles rechronométrée juste après le rendu : ce Mac a-t-il ralenti ?
      cancel [t3 …]                            arrête le rendu en cours, ou retire des travaux
      clear                                    vide la file et arrête le rendu en cours
      set beta [OPTION on|off]                 les options Bêta des Réglages, comme un clic ; seul, les lit
      set neural-engine [on|off]               diagnostic : off interdit le Neural Engine jusqu'à la fermeture de l'app ; seul, le lit
      set save-images [FOLDER|off]             Enregistrer chaque image dans… des Réglages : chaque image nouvelle en PNG ; seul, le lit
      set updates [on|off]                     Vérifier au lancement, des Réglages : chaque lancement demande à GitHub la dernière version ; seul, le lit
      set memory [Go|default]                  Limite de mémoire, de Réglages › Mac : le plus qu'un rendu tient (B) ; seul, la lit
      set preview [on|off]                     Aperçu à chaque pas, dans la ligne : l'image qui se forme après chaque pas ; seul, le lit
      set debug-live [on|off]                  les rendus suivants enregistrent leur trace, pour « trace » ; aucun interrupteur dans la fenêtre ; seul, le lit
      set short-prompts [on|off]               Écrire les prompts courts : un modèle qui veut un prompt détaillé fait d'abord écrire un court
      set assistant [on|off]                   Assistant, des Réglages : l'invite de ⌘K, pour dire ce qu'on veut en langue courante ; seul, le lit
      set text-encoder [FILE]                  le fichier où le modèle de la fenêtre lit son encodeur de texte, tout mélange se rend ; seul, le lit
      set dit [FILE]                           de même pour son DiT
      set vae [FILE]                           de même pour son VAE
      set model [ID]                           le modèle de la ligne ; seul, le lit, comme chacun de ceux-ci
      set steps [N|default]                    les pas de la ligne
      set guidance [N|default]                 son guidage, sur un modèle qui guide
      set size [WxH|3:4@2K]                    sa taille
      set seed [N|random|same]                 sa graine : gardée, ou tirée
      set images [N]                           combien d'images
      set solver [NAME]                        son solveur
      set lora [NAME STRENGTH|on|off|remove]   une LoRA de sa pile, ajoutée si elle n'y est pas
      compiled [erase]                         ce que Core AI a compilé pour ce Mac pèse ; erase : l'efface, comme Réglages › Mac
      history [N]                              les images de la session (la plus récente d'abord)
      save i7 [i8 …] DEST [--format F]         écrit des images (.png/.jpg/.heic), des vidéos (.mp4/.mov), leur son (.wav/.m4a), ou un dossier
      vary i7 subtle|strong [--batch N]        variations d'une image (mêmes réglages, même graine)
      enlarge i7 [--download]                  l'image ×4, par la super-résolution de macOS → son image (i8)
      enlarge i7|FICHIER --detailed [--factor N] [--creativity N]   par Kandinsky ImageSR 2.0, dans la file → son travail (t5)
      ask "<ce que vous voulez>" [--image IMAGE]
                                               l'assistant : le modèle, ses réglages et le prompt posés dans la ligne, la suite dite
      rewrite "<texte>" [--for ID]             le rédacteur : un prompt réécrit pour un modèle → son texte
      describe <image|i7> [--for ID]           le rédacteur : une image racontée en prompt → son texte
      instructions [rewrite|describe|edit|assistant [request|screen|plan|prompt]] [--for ID] [--set "<texte>" | --file CHEMIN | --restore]
                                               ce qui est dit au rédacteur, pour chaque modèle, et les préférences de l'assistant
      lora note "<nom>" "<phrase>"             ce que fait une LoRA, dit à l'assistant à côté de son nom
      start-image [<image|i7>] [--strength S] · start-image --remove
                                               l'image de départ (img2img) : une image de la ligne, et sa force
      lab · lab add|role|remove …              la ligne de la fenêtre : son texte et ses images, un rôle chacune
      lab text "<texte>" · lab generate        son texte comme tapé, et un clic sur son « Générer »
      subjects · subjects add IMAGE … · subjects remove NOM
                                               les sujets nommés qu'un prompt cite par @nom (help subjects)
      settings [VOLET]                         ouvre les Réglages sur un volet
      bracket RÉGLAGE · bracket close          un clic sur le ± d'un réglage : sa bulle ouverte (solver, guidance, seed, dit, start, loras, lora NOM)
      bracket RÉGLAGE VALEURS · bracket RÉGLAGE off ses valeurs posées sans la bulle (guidance 2,3,4), ou son axe retiré
      line fold|unfold|write|new|resume|back|model|loras|steps|size|seed
                                               les réglages de la ligne, dans leur panneau (⌥⌘R) ou rangés, ou la bulle d'un mot ; une nouvelle image, ou le retour à la recette
      preset · preset save|use|remove NAME     les presets de la ligne : un modèle et ses réglages sous un nom
      preset rename NAME NEW · preset export NAME FILE · preset import FILE
      zoom in|out|fit|gallery                  Présentation › Zoom avant, Zoom arrière, Taille ajustée (⌘+ ⌘− ⌘0) : l'image, les cases d'une série, ou plus loin la pellicule
      information on|off                       Fenêtre › Informations (⌘I) : comment l'image a été calculée, étage par étage
      compare i7 i8 [i9 i10] | compare off     de deux à quatre images côte à côte dans la fenêtre, ou retour à une seule
      gesture click|move|drag|scroll|pinch|key|type|watch …
                                               un geste de la main sur une fenêtre, en événements, et si la fenêtre a suivi
      snapshot FICHIER.png [--window F] [--appearance light|dark]
                                               une fenêtre dessinée par l'app dans un PNG (sans capture d'écran, marche en ssh)
      remove i7 [i8 …] · remove g2             Retirer de la pellicule, une image ou une série · undo [--redo] : ⌘Z, ⇧⌘Z
      star i7 [i8 …] [--off] · star only|all   une étoile sur des images · les étoilées seules dans la pellicule, ou toutes
      again <i7|fichier.png> · reuse <i7|g2|t3|fichier.png>
                                               Rendre à nouveau (même graine) · une nouvelle image commencée avec la recette d'une image, d'une série,
                                               d'un PNG d'un autre jour
      crop i7 --box X,Y,W,H | --ratio P:Q      Recadrer… → une nouvelle image (i8)
      sheet g2 FICHIER.png|DOSSIER             Exporter la planche… (les images d'une série côte à côte, légendées, écrites là)
      install stop                             arrête l'installation en cours
      uninstall ID [--stack S]|downloads|legacy [--yes]
                                               Désinstaller / Retirer une pile / Jeter / Libérer… (les fichiers qui ne servent plus) : sans --yes, dit
                                               ce qui partirait et la place libérée
      macs [connect|disconnect NOM] · compute NOM|this
                                               les Mac appairés et leur état · Rendu › Calculer sur
      library [move DOSSIER|home [--yes]|open DOSSIER|local]
                                               où vivent les modèles : Déplacer la bibliothèque…, Ramener, Ouvrir, Utiliser celle de ce Mac
      help [sujet]                             cette référence

    RIEN NE DÉPEND D'UN CLIC, sauf appairer un Mac, accepter une licence, « Prêter ce Mac » et « Oublier » : ceux-là restent dans la fenêtre.
    Une commande qui retire ou déplace des modèles n'agit qu'avec --yes.

    ÉDITER : silicontrol add --model qwen-image-2.1 --ref photo.png --ref chien.png "put the dog of image 2 next to her"
      autant de --ref que la mémoire et l'encodeur de texte en tiennent, dans l'ordre ; le premier est l'image 1, celle qu'on édite (help edit)

    PARTIR D'UNE IMAGE (img2img) : silicontrol add --image photo.png --strength 0.65 "a lighthouse at dusk"
      Z-Image, Anima, Krea 2, MOSS-Image, Ideogram 4.6, FLUX.2 klein 4B et FLUX.2 klein 9B ; 0 garde l'image, 1 l'ignore (help start-image)

    AUTRES PAGES : help edit · help errors · help recipes · help all (toute la référence d'un coup)
    Les commandes, options et clés JSON sont en anglais ; seuls les textes sont traduits.
    """)

    static let contractPages: [String: Page] = [
        "contract": Page(en: """
        THE CONTRACT — what holds for every command

        1. stdout only contains JSON lines, one per line (ASCII keys, sorted: jq '.job' works).
           Nothing else is written there. The one exception is the client printing the "help"
           text of a help answer raw.
        2. The LAST line is the verdict: {"ok": true, …} or {"ok": false, …}.
        3. The lines before it: those of add --wait, grid --wait, wait and follow carry
           "type": added, image, sheet (a grid's, written with --out), start, stage, step, end. rewrite and describe
           have their own: started, waiting_for_machine, loading, text (help rewrite); ask, started and step (help ask);
           ceilings, started and timed (help ceilings); library move|home --yes, started and progress (help library);
           measure, render (help measure).
        4. A failure: {"ok": false, "error": "<code>", "message": "<sentence>", "hint": "<what to do>"}.
           The code is stable (help errors); "hint" is not always there. "message" and "hint" are
           in the app's language; only "error" is meant for programs.
        5. Exit code: 0 verdict ok · 1 verdict ok:false · 2 usage error · 3 the app cannot be
           reached (not running and not launchable, not answering, or quit before its verdict).
        6. Short names, numbered within the app's session and lost when it quits:
           t3 = a job (one request: 1 to 8 images) · i7 = an image of the history ·
           g2 = a grid, or a series of the window (one job per cell, each cell an image of the history) ·
           g2c3 = a cell of a grid, by its rank in reading order (row × columns + column), from 0.
           A bare number is also accepted for a job (3 = t3).
        7. Nothing is written to disk without --out or save: the history lives in the app.
        8. Relative paths resolve against the terminal's current directory.
        9. Same arguments, same seed, same model, with the Neural Engine off (help set) and the same macOS: the same image,
           bit for bit. With it on the engine may move work to the Neural Engine from one render to the next, and the
           pixels may differ slightly.
        10. Closing the app's window empties its queue and stops the render; the app stays open.
        11. A word of two dashes is a flag, wherever it is: one the command does not take is refused, by name ("usage").
            A lone -- ends the flags: a text, a file or a folder whose name begins with -- is written after it:
            silicontrol add -- "--ar 16:9 a lighthouse at dusk". --help or -h before it asks for the command's page;
            after it, they are words.
        """, fr: """
        LE CONTRAT — ce qui vaut pour toutes les commandes

        1. stdout ne contient que des lignes JSON, une par ligne (clés ASCII, triées :
           jq '.job' marche). Rien d'autre n'y est écrit, sauf le client qui imprime tel quel
           le texte "help" d'une réponse d'aide.
        2. La DERNIÈRE ligne est le verdict : {"ok": true, …} ou {"ok": false, …}.
        3. Les lignes d'avant : celles d'add --wait, grid --wait, wait et follow portent
           "type" : added, image, sheet (celle d'une grille, écrite avec --out), start, stage, step, end. rewrite et
           describe ont les leurs : started, waiting_for_machine, loading, text (help rewrite) ; ask, started et step (help ask) ;
           ceilings, started et timed (help ceilings) ; library move|home --yes, started et progress
           (help library) ; measure, render (help measure).
        4. Un échec : {"ok": false, "error": "<code>", "message": "<phrase>", "hint": "<quoi faire>"}.
           Le code est stable (help errors) ; "hint" n'est pas toujours là. "message" et "hint"
           sont dans la langue de l'app ; seul "error" est fait pour les programmes.
        5. Code de sortie : 0 verdict ok · 1 verdict ok:false · 2 erreur d'usage · 3 l'app est
           injoignable (pas ouvert et impossible à lancer, ne répond pas, ou a quitté avant son verdict).
        6. Noms courts, numérotés dans la session de l'app et perdus quand elle quitte :
           t3 = un travail (une demande : 1 à 8 images) · i7 = une image de l'historique ·
           g2 = une grille, ou une série de la fenêtre (un travail par case, chaque case une image de l'historique) ·
           g2c3 = une case d'une grille, par son rang dans l'ordre de lecture (ligne × colonnes + colonne), depuis 0.
           Un nombre nu est aussi accepté pour un travail (3 = t3).
        7. Rien n'est écrit sur disque sans --out ou save : l'historique vit dans l'app.
        8. Les chemins relatifs se résolvent contre le répertoire courant du terminal.
        9. Mêmes arguments, même graine, même modèle, le Neural Engine éteint (help set) et sous le même macOS : la même
           image, au bit près. Allumé, le moteur peut confier du travail au Neural Engine d'un rendu à l'autre, et les
           pixels peuvent différer légèrement.
        10. Fermer la fenêtre de l'app vide sa file et arrête le rendu ; l'app reste ouverte.
        11. Un mot de deux tirets est une option, où qu'il soit : une option que la commande ne prend pas est refusée,
            nommée (« usage »). Un -- seul clôt les options : un texte, un fichier ou un dossier dont le nom commence par --
            s'écrit après lui : silicontrol add -- "--ar 16:9 a lighthouse at dusk". --help ou -h avant lui demande la page
            de la commande ; après lui, ce sont des mots.
        """),

        "wait": Page(en: """
        silicontrol wait [t3 t4 …] [--out D]
        silicontrol wait g2 [--out D]

        Blocks until the jobs are done — or, for a grid (g2: a « grid » or a series of the window), until its last cell: its
        cells' lines, then, with --out, its sheet written there too and a "type": "sheet" line, then the verdict with "grid"
        (help grid). With no job named: all those running or waiting at the
        time of the call — including those started by others (the mouse); naming your jobs
        (t3 t4) waits only for yours. A job that is already done answers at once, even long
        after. Ctrl-C only stops the wait: the renders go on in the app.

        LINES, as they come — one per image:
          {"type": "image", "image": "i7", "job": "t3", "model": "z-image", "prompt": "…",
           "width": 832, "height": 1216, "seed": 42, "steps": 8, "evaluations": 8,
           "seconds": 45.86, "loras": [], "edit": false, "references": 0, "path": "/abs/D/….png"}
          "path" only exists with --out; "write_error" if it could not be written. A cell of a grid or of a
          series also has "grid" (g2) and "cell" (g2c3). "model_prompt": the prompt the model read when it is
          not the one typed (a short prompt written out, a named subject), "writing_seconds" the writer's time,
          counted in "seconds"; "save_error": why Save Every Image To… could not write it.
          Without --out, the image is ONLY in the app's memory (history, lost when it quits):
          « save i7 DEST » writes it later.

        FILE NAMES: <model>[-lora-<name>[@<strength>]…][-p<steps>][-edit]-<W>x<H>-<seed>[-v<seed>x<strength>…].png
          (the strength if it is not 1, the steps if they are not the model's; a variation, each
          variation seed and its strength in hundredths). An existing file is never overwritten: -2, -3… are appended.
          A name stays under 200 bytes: the LoRAs that do not fit become lora+<count>-<hash>, the PNG keeps them all.

        VERDICT:
          {"ok": true, "jobs": [{"job": "t3", "outcome": "done", "images": ["i7"]}]}
          outcome: done · stopped (stopped mid-computation; the images already made stay)
                 · removed (removed from the queue before running) · error (with "message",
                 the engine's sentence in the app's language, and "code", its stable key:
                 "license_not_accepted", "insufficient_memory", "disk_full"…, and "error_detail", the
                 engine's technical detail the window shows under the sentence). An image whose
                 pixels came out unusable (black or blank) is never kept: a job that loses them all
                 is "error", code "non_finite_image", its message naming where (the DiT or the VAE);
                 a job of several seeds that loses some is "done" with the others, and each one lost
                 is a line of its "warnings": "non_finite_image: seed 43: <where>". A render whose
                 engine stopped (past this Mac's budget B, or a crash) is "error", code
                 "engine_stopped"; one silent for ten minutes, "engine_silent"; one of another build
                 than the app, "engine_mismatch". The jobs waiting behind it go on, in a new engine.
          "warnings": the engine's own lines during the job's render (English), when it wrote any.
          If a job is not "done": "ok": false, "error": "render", exit 1.

        FAILURES: usage, unknown_job, write.
        """, fr: """
        silicontrol wait [t3 t4 …] [--out D]
        silicontrol wait g2 [--out D]

        Bloque jusqu'à ce que les travaux aient fini — ou, pour une grille (g2 : une « grid » ou une série
        de la fenêtre), jusqu'à sa dernière case : les lignes de ses cases, puis, avec --out, sa planche
        écrite là aussi et une ligne "type": "sheet", puis le verdict avec "grid" (help grid). Sans travail nommé : tous ceux qui tournent
        ou attendent au moment de l'appel — y compris ceux lancés par d'autres (la souris) ; nommer
        ses travaux (t3 t4) n'attend que les siens. Un travail déjà fini répond tout de suite, même
        longtemps après. Ctrl-C n'arrête que l'attente : les rendus continuent dans l'app.

        LIGNES, au fil de l'eau — une par image :
          {"type": "image", "image": "i7", "job": "t3", "model": "z-image", "prompt": "…",
           "width": 832, "height": 1216, "seed": 42, "steps": 8, "evaluations": 8,
           "seconds": 45.86, "loras": [], "edit": false, "references": 0, "path": "/abs/D/….png"}
          "path" n'existe qu'avec --out ; "write_error" s'il n'a pas pu être écrit. Une case d'une grille ou
          d'une série a aussi "grid" (g2) et "cell" (g2c3). "model_prompt" : le prompt que le modèle a lu s'il
          n'est pas celui tapé (un prompt court récrit, un sujet nommé), "writing_seconds" le temps du
          rédacteur, compté dans "seconds" ; "save_error" : pourquoi « Enregistrer chaque image » n'a pas pu l'écrire.
          Sans --out, l'image n'est QUE dans la mémoire de l'app (historique, perdu quand elle
          quitte) : « save i7 DEST » l'écrit plus tard.

        NOMS DES FICHIERS : <model>[-lora-<nom>[@<force>]…][-p<pas>][-edit]-<W>x<H>-<seed>[-v<graine>x<force>…].png
          (la force si elle n'est pas 1, les pas s'ils ne sont pas ceux du modèle ; une variation,
          chaque graine de variation et sa force en centièmes). Un fichier présent n'est jamais écrasé : -2, -3…
          sont ajoutés. Un nom reste sous 200 octets : les LoRA qui n'y tiennent pas deviennent lora+<nombre>-<empreinte>,
          le PNG les garde toutes.

        VERDICT :
          {"ok": true, "jobs": [{"job": "t3", "outcome": "done", "images": ["i7"]}]}
          outcome : done · stopped (arrêté en plein calcul ; les images déjà faites restent)
                  · removed (retiré de la file avant de tourner) · error (avec "message", la
                  phrase du moteur dans la langue de l'app, et "code", sa clé stable :
                  "license_not_accepted", "insufficient_memory", "disk_full"…, et "error_detail", le
                  détail technique du moteur que la fenêtre montre sous la phrase). Une image dont
                  les pixels sont sortis inutilisables (noire ou vide) n'est jamais gardée : un
                  travail qui les perd toutes est "error", code "non_finite_image", son message
                  disant où (le DiT ou le VAE) ; un travail de plusieurs graines qui en perd
                  quelques-unes est "done" avec les autres, et chaque image perdue est une ligne de
                  ses "warnings" : "non_finite_image: seed 43: <où>". Un
                  rendu dont le moteur s'est arrêté (au-delà du budget B de ce Mac, ou un plantage)
                  est "error", code "engine_stopped" ; muet dix minutes, "engine_silent" ; d'une
                  autre version que l'app, "engine_mismatch". Les travaux qui attendaient derrière
                  lui continuent, dans un moteur neuf.
          "warnings" : les lignes du moteur pendant le rendu du travail (en anglais), s'il en a écrit.
          Si un travail n'est pas "done" : "ok": false, "error": "render", sortie 1.

        ÉCHECS : usage, unknown_job, write.
        """),

        "status": Page(en: """
        silicontrol status

        What the app is doing now. Does not block.

        Answer:
          {"ok": true,
           "running": {"job": "t3", "stage": "denoising", "compiling": false, "waiting_for_machine": false, "batch_image": 1, "step": 4,
                       "steps_total": 8, "fraction": 0.52, "remaining_s": 21.3, "model": "z-image",
                       "cycle": {"ane_rows": 2560, "rows": 4096, "seconds": 8.39, "tflops": 6.1,
                                 "ane_tflops": 3.4, "gpu_tflops": 4.2, "ane_busy": 0.56, "gpu_busy": 0.91},
                       "prompt": "…", "seeds": [42], …} | null,
           "queue": [{"job": "t4", "estimate_s": 45.2, …}, …],
           "waiting_for_license": [{"job": "t5", "state": "waiting_for_license",
                                    "license": "Qwen Research (non-commercial)", "license_urls": […], "model": …}, …],
           "installing": {"title": "Installing Z-Image Turbo", "last": "Downloading z_image_turbo_bf16.safetensors: 42 %",
                          "received_bytes": 5170000000, "total_bytes": 12310000000} | null,
           "queue_remaining_s": 66.5, "remaining_complete": true,
           "history_images": 12, "library": "/Users/…/Siliconed",
           "line": {"recipe_of": "i7", "new_image": false, …} (help line), "beta": {"size_scales": false, …}, "neural_engine": true, "compiling": false,
           "preparing": {"model": "anima", "width": 1024, "height": 1024, "at": 12, "of": 133,
                         "next": ["z-image"], "fraction": 0.42} | null,
           "prepares_after": "image" | "queue" | null,
           "start_image": {…} | null, "last_image": {…} | null, "computing_on": "Mac mini" | null,
           "memory": {"budget_bytes": 10737418240, "chosen": false, "default_bytes": 10737418240,
                      "range_bytes": [4294967296, 11811160064]}}

        beta               : the Beta options of Settings (help set): size_scales, negative_lora.
        neural_engine      : true, or false after « set neural-engine off » until the app quits (help set).
        start_image        : the line's starting image (help start-image): {"name", "width", "height", "strength", "used", …}, or null.
        computing_on       : the other Mac the window computes on (Render › Compute On), or null for this Mac.
        memory             : B, the most a render holds on this Mac (help set): the user's, or the default (¾ of the memory
                             less 2 GB), and the range it may be set in.
        last_image         : the image the line's video ends on, or null.
        stage              : writing (a short prompt written out), text, image (encoding a reference), denoising, decoding.
        compiling          : true while Core AI compiles a function its cache does not hold (a model's first render, a new
                             size): what the render waits for then is paid once, and remaining_s does not count it. At the
                             top, also while no render runs: the app compiles ahead what the form's next render needs (its
                             model, size, LoRA, Neural Engine), and every installed model after an update.
        preparing          : what the app compiles ahead, while it does (the window's band says it): the model and size,
                             the function it is at of those of that key, the models after it, and how far the whole is,
                             in time (0 to 1); null otherwise.
        prepares_after     : what this Mac's form asks for (a model, a size, a LoRA…) was chosen while a render runs: it is
                             prepared after that image ("image"), or after the queue ("queue"), never beside it; null
                             otherwise. A waiting job in that case makes remaining_complete false.
        cycle              : the DiT's last step, as the Machine window shows each: the Neural Engine's rows of those it
                             could take (0: the GPU alone), its seconds, its TFLOP/s — the block's, and the Neural Engine's
                             and the GPU's over their own calls (null where they were not timed). Under Debug Live (help
                             set), ane_busy and gpu_busy: each unit's busy seconds over the step's (help trace says where
                             it idled); null otherwise.
        steps_total        : the model's evaluations, not the requested steps.
        remaining_s        : null until the app has a measurement for this render.
        remaining_complete : false if a waiting job has no estimate, or still has to be prepared (queue_remaining_s is a minimum).
        installing         : an installation in progress: {"title", "last" (the line the window shows),
                             "received_bytes", "total_bytes" (of this installation's files; absent before
                             the first one starts)}; renders wait until it ends (add, grid and vary answer "busy").
        waiting_for_machine: in "running", true while another program renders on this Mac: the render starts, and the
                             queue goes on, once it is done; « cancel » stops it.
        waiting_for_license: jobs the engine refused because their model's license is not accepted
                             (help models, "license_accepted"). They wait out of the queue for the
                             user's answer in the app's sheet: accepted, they go back to the head of
                             the queue; declined, they end in "error", "code": "license_not_accepted".
                             « wait » waits for them, « cancel t5 » removes them. Nothing can accept
                             from the terminal: the user reads the license in the app.
        """, fr: """
        silicontrol status

        Ce que fait l'app maintenant. Ne bloque pas.

        Réponse :
          {"ok": true,
           "running": {"job": "t3", "stage": "denoising", "compiling": false, "waiting_for_machine": false, "batch_image": 1, "step": 4,
                       "steps_total": 8, "fraction": 0.52, "remaining_s": 21.3, "model": "z-image",
                       "cycle": {"ane_rows": 2560, "rows": 4096, "seconds": 8.39, "tflops": 6.1,
                                 "ane_tflops": 3.4, "gpu_tflops": 4.2, "ane_busy": 0.56, "gpu_busy": 0.91},
                       "prompt": "…", "seeds": [42], …} | null,
           "queue": [{"job": "t4", "estimate_s": 45.2, …}, …],
           "waiting_for_license": [{"job": "t5", "state": "waiting_for_license",
                                    "license": "Qwen Research (non-commercial)", "license_urls": […], "model": …}, …],
           "installing": {"title": "Installing Z-Image Turbo", "last": "Downloading z_image_turbo_bf16.safetensors: 42 %",
                          "received_bytes": 5170000000, "total_bytes": 12310000000} | null,
           "queue_remaining_s": 66.5, "remaining_complete": true,
           "history_images": 12, "library": "/Users/…/Siliconed",
           "line": {"recipe_of": "i7", "new_image": false, …} (help line), "beta": {"size_scales": false, …}, "neural_engine": true, "compiling": false,
           "preparing": {"model": "anima", "width": 1024, "height": 1024, "at": 12, "of": 133,
                         "next": ["z-image"], "fraction": 0.42} | null,
           "prepares_after": "image" | "queue" | null,
           "start_image": {…} | null, "last_image": {…} | null, "computing_on": "Mac mini" | null,
           "memory": {"budget_bytes": 10737418240, "chosen": false, "default_bytes": 10737418240,
                      "range_bytes": [4294967296, 11811160064]}}

        beta               : les options Bêta des Réglages (help set) : size_scales, negative_lora.
        neural_engine      : true, ou false après « set neural-engine off » jusqu'à la fermeture de l'app (help set).
        start_image        : l'image de départ de la ligne (help start-image) : {"name", "width", "height", "strength", "used", …}, ou null.
        computing_on       : l'autre Mac sur lequel la fenêtre calcule (Rendu › Calculer sur), ou null pour ce Mac.
        memory             : B, le plus qu'un rendu tient sur ce Mac (help set) : celui de l'utilisateur, ou le défaut (¾ de
                             la mémoire moins 2 Go), et la plage où il se règle.
        last_image         : l'image sur laquelle finit la vidéo de la ligne, ou null.
        stage              : writing (un prompt court rédigé), text, image (encodage d'une référence), denoising, decoding.
        compiling          : true tant que Core AI compile une fonction que son cache n'a pas (le premier rendu d'un
                             modèle, une taille neuve) : ce que le rendu attend alors se paie une fois, remaining_s ne le compte pas.
                             En tête, aussi quand aucun rendu ne tourne : l'app compile d'avance ce dont le prochain rendu du
                             formulaire a besoin (son modèle, sa taille, son LoRA, le Neural Engine), et chaque modèle installé
                             après une mise à jour.
        preparing          : ce que l'app compile d'avance, tant qu'elle le fait (la barre de la fenêtre le dit) : le modèle
                             et la taille, la fonction où elle en est de celles de cette clé, les modèles après lui, et l'avancement
                             du tout, en temps (0 à 1) ; null sinon.
        prepares_after     : ce que demande le formulaire de ce Mac (un modèle, une taille, un LoRA…) a été choisi pendant un
                             rendu : il se prépare après cette image ("image"), ou après la file ("queue"), jamais à côté ;
                             null sinon. Un travail en attente dans ce cas met remaining_complete à false.
        cycle              : le dernier pas du DiT, comme la fenêtre Machine montre chacun : les rangées du Neural Engine
                             sur celles qu'il pouvait prendre (0 : le GPU seul), ses secondes, ses TFLOP/s — ceux du bloc, et
                             ceux du Neural Engine et du GPU sur leurs propres appels (null où ils n'ont pas été chronométrés).
                             Sous Debug live (help set), ane_busy et gpu_busy : les secondes occupées de chaque unité sur
                             celles du pas (help trace dit où elle a attendu) ; null sinon.
        steps_total        : les évaluations du modèle, pas les pas demandés.
        remaining_s        : null tant que l'app n'a pas de mesure pour ce rendu.
        remaining_complete : false si un travail en attente n'a pas d'estimation, ou reste à préparer (queue_remaining_s est un minimum).
        installing         : une installation en cours : {"title", "last" (la ligne que la fenêtre montre),
                             "received_bytes", "total_bytes" (des fichiers de cette installation ; absents avant
                             le premier)} ; les rendus attendent sa fin (add, grid et vary répondent "busy").
        waiting_for_machine: dans "running", true tant qu'un autre programme rend sur ce Mac : le rendu part, et la
                             file continue, dès qu'il a fini ; « cancel » l'arrête.
        waiting_for_license: les travaux que le moteur a refusés parce que la licence de leur modèle
                             n'est pas acceptée (help models, "license_accepted"). Ils attendent hors
                             de la file la réponse de l'utilisateur dans la feuille de l'app : acceptée,
                             ils reviennent en tête de file ; refusée, ils finissent en "error",
                             "code": "license_not_accepted". « wait » les attend, « cancel t5 » les
                             retire. Rien ne peut accepter depuis le terminal : l'utilisateur lit la
                             licence dans l'app.
        """),

        "trace": Page(en: """
        silicontrol trace

        What the render under way, or the last one, executed, stage by stage. Does not block.

        Answer:
          {"ok": true, "debug_live": true,
           "stages": [{"stage": "text", "compiled_s": 0, "work": [{"tflops": 2.1, "seconds": 0.42, "end": 1.03, "ane_fraction": 0}],
                       "memory": {"budget_bytes": 10737418240, "process_bytes": 5368709120, "held_bytes": 5100273664,
                                  "counted_bytes": 5153960755, "neural_engine_bytes": 0},
                       "engine_stages": [{"name": "…", "opened": 0.31, "closed": 1.10,
                                          "opening": [{"name": "plan", "seconds": 0.04}, {"name": "arena", "seconds": 0.01}, …],
                                          "closing": [{"name": "let go", "seconds": 0.02}],
                                          "runs": [{…occupancy…}]}]},
                      {"stage": "denoising", "work": […],
                       "cycles": [{"index": 1, "ane_rows": 2560, "rows": 4096, "seconds": 8.39, "end": 9.8, "tflops": 6.1,
                                   "ane_tflops": 3.4, "gpu_tflops": 4.2,
                                   "occupancy": {"seconds": 8.39, "ane_busy": 4.7, "gpu_busy": 7.6,
                                                 "ane_idle": {"across_alone": 3.0, "at_groups": 0.4, "between": 0.1, "inside": 0, "outside": 0.2},
                                                 "gpu_idle": {…, "inside": 0.1}, "ane_waited_copies": 0, "gpu_waited_disk": 0, "unread": 0,
                                                 "steps": [{"unit": "ane", "name": "…", "calls": 90, "rows": 46080,
                                                            "seconds": 1.9, "tflops": 3.6}, …]}}, …]},
                      {"stage": "decoding", "work": […], "engine_stages": […]}]}

        compiled_s     : the seconds Core AI compiled functions its cache did not hold, while the render was at that stage.
        work           : in every render, what each engine stage's calls executed over their span — from the first call
                         to the last done, the waits between included: a text encoder's, a decoder's for each image, the
                         DiT's whole —, its TFLOP/s, its seconds, its end, the Neural Engine's fraction of its FLOP.
        memory         : in every render, what the stage held at its most: "process_bytes" the process's footprint, held
                         under "budget_bytes" (B); "held_bytes" what of it lay above the floor the stage opened on, a
                         stage opened beside it included; "counted_bytes", the least its plan counted there before it
                         began: the weights it then keeps, as B leaves room, come on top; "neural_engine_bytes", what the
                         Neural Engine held besides, which macOS leaves out of the footprint and B does not bound (null in
                         a render made before it was read).
        operations     : in every render, the products, attentions and convolutions the stage's calls executed, the most FLOP
                         first: "operation" its name (unit, kind, elements, shape), "unit" "gpu" or "ane", "flop" of one,
                         "runs" how many times — what ceilings times alone; null in a render made before they were listed.
                         "added" on one the model did not ask for: "rotation" (of codes), "low_rank" (a LoRA's path).
        floor          : the stage's seconds against its operations' alone, as ceilings timed them on this Mac:
                           {"complete": true, "untimed": [], "seconds": 14.1, "ratio": 0.816,
                            "gpu": {"floor": 11.51, "busy": 13.85, "added": {"rotation": 0.8, "low_rank": 0}}, "ane": null,
                            "mac": null, "gap": {"disk": 0, "waits": 0.25, "around": 2.34},
                            "two_units": [{"complete": true, "untimed": [], "seconds": 14.1, "unit": 512, "ane_rows": 512, "ratio": 0.75,
                                           "best": {"ane_rows": 1024, "floor": 10.6}, "kept": {"ane_rows": 512, "floor": 10.9}}]}
                         "seconds" from the first call to the last done; "floor" the unit's operations, each its seconds
                         alone times its runs, "added" the part of it the model did not ask for; "ratio" the GPU's floor over
                         "seconds"; "gap" what is past the GPU's floor, its three parts summing to it: "disk" the GPU idle
                         while weights were read, "waits" idle for anything else, "around" its calls past their operations'
                         floor (the light operations between them, or one slower than alone). "mac", once witness was asked
                         after the render: the seconds the Mac's own slowdown added to the GPU's floor, taken out of
                         "around", the gap then summing with it; what is left is the engine's, and the light operations'
                         slowdown; under 0, the Mac ran faster than when its operations were timed. "busy" and "gap" under Debug
                         Live only, null otherwise. An operation never timed is named in "untimed", "complete" is false and
                         the rest null: run ceilings, then trace again. null: a stage that listed no operations.
                         "two_units", under Debug Live only (empty otherwise), one entry a block the Neural Engine may share: its
                         operations timed while the other unit computes its own, then laid in the block's order at every
                         share of whole units. "best" the share that could end first (0: the GPU alone) and the least it
                         takes, "kept" the same for the share the engine ended at, "ratio" the best floor over the block's
                         "seconds". No share is left out for the memory it takes. It has its own "complete" and "untimed".
        compute        : at the top, what each unit computed over the render: "step", the seconds of a bucket, and "buckets",
                         [{"at", "ane_tflops", "gpu_tflops"}], "at" its start.
        witness        : at the top, what witness answered for this render; null, never asked.
        cycles         : the DiT's steps, as in status ("cycle"); "occupancy" under Debug Live only, null otherwise.
        occupancy      : where a run's seconds went: each unit's busy seconds, and where each stood idle — across_alone
                         between two of its calls with a step of the GPU alone between them (the Neural Engine has nothing
                         to do meanwhile; the GPU waits for its last calls before that step), at_groups at the start of a
                         layer, between two calls of one stretch, inside a call of the GPU's (between two of its command
                         buffers), outside before its first call and after its last —; the GPU is busy where Metal says
                         it computed a command buffer, from its start to its end, not while a call is merely in flight;
                         each step's calls on each unit: "ane", "beside" (the GPU past the Neural Engine's rows),
                         "alone" (the GPU's own steps), "edge" (a block's edges, the GPU's),
                         "copy" (the CPU's copies of the Neural Engine's weights, neither unit's);
                         ane_waited_copies, what the Neural Engine's calls waited for those copies once everything else
                         they wait for was done; gpu_waited_disk, what the GPU stood idle while weights were read, their
                         waits themselves the "ring" step, neither unit's; "unread", the calls whose end was not read.
        engine_stages  : under Debug Live, each engine stage's opening (its plan, the wait for the memory the stages
                         before let go where it waited, arena, residents, ring, functions) and close (let go), in
                         seconds, from "opened" and "closed" on the render's clock; its "runs", its calls outside the
                         DiT's steps (a text encoder's layers, a decoder's bands). A stage opened beside the one that ran
                         says so: "ahead" (the wait for that one to open), then "beside", or "after" (the wait for its
                         close, where B could not hold both). A stage is the render's stage it made its first call in:
                         the DiT opened during the text is the denoising's.

        Seconds on the render's clock, from its start (the Machine window's). Debug Live (help set) is read as a render
        is asked: turned on during one, it records from the next. What it records stays in memory, the last render's.
        """, fr: """
        silicontrol trace

        Ce qu'a exécuté le rendu en cours, ou le dernier, étage par étage. Ne bloque pas.

        Réponse :
          {"ok": true, "debug_live": true,
           "stages": [{"stage": "text", "compiled_s": 0, "work": [{"tflops": 2.1, "seconds": 0.42, "end": 1.03, "ane_fraction": 0}],
                       "memory": {"budget_bytes": 10737418240, "process_bytes": 5368709120, "held_bytes": 5100273664,
                                  "counted_bytes": 5153960755, "neural_engine_bytes": 0},
                       "engine_stages": [{"name": "…", "opened": 0.31, "closed": 1.10,
                                          "opening": [{"name": "plan", "seconds": 0.04}, {"name": "arena", "seconds": 0.01}, …],
                                          "closing": [{"name": "let go", "seconds": 0.02}],
                                          "runs": [{…occupancy…}]}]},
                      {"stage": "denoising", "work": […],
                       "cycles": [{"index": 1, "ane_rows": 2560, "rows": 4096, "seconds": 8.39, "end": 9.8, "tflops": 6.1,
                                   "ane_tflops": 3.4, "gpu_tflops": 4.2,
                                   "occupancy": {"seconds": 8.39, "ane_busy": 4.7, "gpu_busy": 7.6,
                                                 "ane_idle": {"across_alone": 3.0, "at_groups": 0.4, "between": 0.1, "inside": 0, "outside": 0.2},
                                                 "gpu_idle": {…, "inside": 0.1}, "ane_waited_copies": 0, "gpu_waited_disk": 0, "unread": 0,
                                                 "steps": [{"unit": "ane", "name": "…", "calls": 90, "rows": 46080,
                                                            "seconds": 1.9, "tflops": 3.6}, …]}}, …]},
                      {"stage": "decoding", "work": […], "engine_stages": […]}]}

        compiled_s     : les secondes où Core AI a compilé des fonctions absentes de son cache, le rendu à cette étape.
        work           : dans tout rendu, ce qu'ont exécuté les appels de chaque étage du moteur sur leur durée — du premier
                         appel au dernier fini, les attentes entre eux comprises : d'un encodeur de texte, d'un décodeur à
                         chaque image, du DiT entier —, ses TFLOP/s, ses secondes, sa fin, la part de ses FLOP au Neural Engine.
        memory         : dans tout rendu, ce que l'étape a tenu au plus : "process_bytes" l'empreinte du processus, tenue
                         sous "budget_bytes" (B) ; "held_bytes" ce qui en dépassait le plancher où l'étape s'est ouverte,
                         un étage ouvert à côté compris ; "counted_bytes", le moins que son plan y comptait avant de
                         commencer : les poids gardés ensuite, selon la place sous B, s'y ajoutent ;
                         "neural_engine_bytes", ce que le Neural Engine tenait en plus, que macOS laisse hors de l'empreinte et que B ne borne pas
                         (null dans un rendu d'avant cette lecture).
        operations     : dans tout rendu, les produits, attentions et convolutions exécutés par les appels de l'étape, le
                         plus de FLOP d'abord : "operation" son nom (unité, genre, éléments, forme), "unit" "gpu" ou "ane",
                         "flop" d'une seule, "runs" combien de fois — ce que ceilings chronomètre seul ; null dans un rendu
                         d'avant cette liste.
                         "added" sur celle que le modèle n'a pas demandée : "rotation" (des codes), "low_rank" (le chemin
                         d'une LoRA).
        floor          : les secondes de l'étape contre celles de ses opérations seules, chronométrées par ceilings sur ce Mac :
                           {"complete": true, "untimed": [], "seconds": 14.1, "ratio": 0.816,
                            "gpu": {"floor": 11.51, "busy": 13.85, "added": {"rotation": 0.8, "low_rank": 0}}, "ane": null,
                            "mac": null, "gap": {"disk": 0, "waits": 0.25, "around": 2.34},
                            "two_units": [{"complete": true, "untimed": [], "seconds": 14.1, "unit": 512, "ane_rows": 512, "ratio": 0.75,
                                           "best": {"ane_rows": 1024, "floor": 10.6}, "kept": {"ane_rows": 512, "floor": 10.9}}]}
                         "seconds" du premier appel au dernier fini ; "floor" les opérations de l'unité, chacune ses secondes
                         seule fois ses passages, "added" la part que le modèle n'a pas demandée ; "ratio" le plancher du GPU
                         sur "seconds" ; "gap" ce qui dépasse le plancher du GPU, ses trois parts en font la somme : "disk" le
                         GPU arrêté pendant qu'on lisait des poids, "waits" arrêté pour toute autre raison, "around" ses appels
                         au-delà du plancher de leurs opérations (les opérations légères entre elles, ou une plus lente que
                         seule). "mac", une fois witness demandé après le rendu : les secondes que le ralentissement du Mac
                         a ajoutées au plancher du GPU, retirées de "around", l'écart faisant alors la somme avec elles ; ce
                         qui reste est au moteur, avec le ralentissement des opérations légères ; sous 0, le Mac allait plus
                         vite que quand ses opérations ont été chronométrées. "busy" et "gap" sous Debug live seulement, null sinon. Une opération jamais chronométrée est
                         nommée dans "untimed", "complete" vaut false et le reste null : lancer ceilings, puis trace à nouveau.
                         null : une étape qui n'a pas listé d'opérations.
                         "two_units", sous Debug live seulement (vide sinon), une entrée par bloc que le Neural Engine peut
                         partager : ses opérations chronométrées pendant que l'autre unité calcule les siennes, puis mises dans
                         l'ordre du bloc à chaque part en unités entières. "best" la part qui pourrait finir la première (0 :
                         le GPU seul) et le moins qu'elle prend, "kept" de même pour la part où le moteur a fini, "ratio" le
                         meilleur plancher sur les "seconds" du bloc. Aucune part n'est écartée pour la mémoire qu'elle prend.
                         Ses propres "complete" et "untimed".
        compute        : en tête, ce que chaque unité a calculé au fil du rendu : "step", les secondes d'une tranche, et
                         "buckets", [{"at", "ane_tflops", "gpu_tflops"}], "at" son début.
        witness        : en tête, ce que witness a répondu pour ce rendu ; null, jamais demandé.
        cycles         : les pas du DiT, comme dans status ("cycle") ; "occupancy" sous Debug live seulement, null sinon.
        occupancy      : où sont allées les secondes d'un passage : les secondes occupées de chaque unité, et où chacune a
                         attendu — across_alone entre deux de ses appels séparés par une étape du GPU seul (le Neural
                         Engine n'a rien à faire pendant ce temps ; le GPU attend ses derniers appels avant cette étape),
                         at_groups au début d'une couche, between entre deux appels d'un même enchaînement, inside à
                         l'intérieur d'un appel du GPU (entre deux de ses command buffers), outside avant son premier
                         appel et après son dernier — ; le GPU est occupé là où Metal dit qu'il a calculé un command
                         buffer, de son début à sa fin, pas pendant qu'un appel est seulement en vol ; les appels de chaque étape sur chaque unité : "ane",
                         "beside" (le GPU après les rangées du Neural Engine), "alone" (les étapes du GPU seul), "edge"
                         (les bords d'un bloc, du GPU), "copy" (les copies des poids du
                         Neural Engine, faites par le CPU, d'aucune des deux unités) ; ane_waited_copies, ce que les appels
                         du Neural Engine ont attendu ces copies une fois prêt tout le reste qu'ils attendent ;
                         gpu_waited_disk, le temps où le GPU était arrêté pendant qu'on lisait des poids, ces attentes
                         elles-mêmes à l'étape "ring", d'aucune des deux unités ; "unread", les appels dont la fin n'a pas
                         été lue.
        engine_stages  : sous Debug live, l'ouverture de chaque étage du moteur (son plan, l'attente de la mémoire lâchée
                         par les étages d'avant là où il a attendu, arène, résidents, anneau, fonctions) et sa fermeture
                         (tout lâcher), en secondes, depuis "opened" et "closed" sur l'horloge du rendu ; ses "runs", ses
                         appels hors des pas du DiT (les couches d'un encodeur de texte, les bandes d'un décodeur). Un étage
                         ouvert à côté de celui qui tournait le dit : "ahead" (l'attente de l'ouverture de celui-ci), puis
                         "beside", ou "after" (l'attente de sa fermeture, là où B ne tenait pas les deux). Un étage est celui
                         de l'étape du rendu où il a fait son premier appel : le DiT ouvert pendant le texte est du débruitage.

        Secondes sur l'horloge du rendu, depuis son début (celle de la fenêtre Machine). Debug live (help set) se lit quand
        un rendu est demandé : allumé pendant l'un, il enregistre à partir du suivant. Ce qu'il enregistre reste en mémoire,
        celui du dernier rendu.
        """),

        "ceilings": Page(en: """
        silicontrol ceilings

        The operations the last render executed — its products, attentions and convolutions, text encoder, DiT and decoder
        together —, each timed alone on this Mac, at its shape, in its elements, on its unit: the least it can take. The
        operations are the render's: for a model, a size or a LoRA, render it first. Blocks until done.

        After a render under Debug Live, also those of the DiT at every share the Neural Engine could take, each timed while the
        other unit computes its own ("gpu … beside ane …"): what trace's "two_units" reads. "runs" is 0 where the render did
        not run it.

        Nothing is timed without this command. What this Mac has timed is kept (this-mac.sqlite) and not timed again, until
        macOS is updated or the Mac goes from its adapter to its battery, or back. Leave the Mac alone meanwhile: what runs
        beside an operation slows it.

        LINES:
          {"type": "started", "model": "z-image", "operations": 86, "to_time": 86, "about_seconds": 17}
          {"type": "timed", "at": 1, "of": 86, "operation": "gpu product si8,si8 1x4096x3840x10240", "unit": "gpu",
           "flop": 322122547200, "runs": 480, "seconds": 0.0072, "about_seconds_left": 9}
        Answer:
          {"ok": true, "model": "z-image", "stopped": false, "untimed": 0,
           "operations": [{"operation": "…", "unit": "gpu", "flop": 322122547200, "runs": 480, "seconds": 0.0072, "tflops": 44.7}, …]}

        seconds        : of one operation alone, the least of its calls, what a call costs by itself left out; 0 under that
                         cost ("tflops" null); null, not timed.
        refused        : on an operation that could not be timed, why.

        Ctrl-C stops it at its next operation, and so does a render, a rewrite or a describe asked meanwhile, which goes
        first ("stopped": true): what was timed is kept, and the next ceilings takes up where it was.

        On a Mac followed, its last render of yours, timed on that Mac.

        FAILURES: usage (an argument), busy (a render running or waiting, the writer, another ceilings), nothing_rendered (no
        render since the app opened), link (the session with the other Mac is down), engine_stopped.
        """, fr: """
        silicontrol ceilings

        Les opérations qu'a exécutées le dernier rendu — ses produits, attentions et convolutions, encodeur de texte, DiT et
        décodeur ensemble —, chacune chronométrée seule sur ce Mac, à sa forme, dans ses éléments, sur son unité : le moins
        qu'elle prend. Les opérations sont celles du rendu : pour un modèle, une taille ou une LoRA, le rendre d'abord.
        Bloque jusqu'à la fin.

        Après un rendu sous Debug live, aussi celles du DiT à chaque part que le Neural Engine pourrait prendre, chacune
        chronométrée pendant que l'autre unité calcule la sienne ("gpu … beside ane …") : ce que lit "two_units" de trace.
        "runs" vaut 0 là où le rendu ne l'a pas exécutée.

        Rien ne se chronomètre sans cette commande. Ce que ce Mac a chronométré est gardé (this-mac.sqlite) et n'est pas
        refait, jusqu'à une mise à jour de macOS ou un passage du secteur à la batterie, ou l'inverse. Laisser le Mac
        tranquille pendant ce temps : ce qui tourne à côté d'une opération la ralentit.

        LIGNES :
          {"type": "started", "model": "z-image", "operations": 86, "to_time": 86, "about_seconds": 17}
          {"type": "timed", "at": 1, "of": 86, "operation": "gpu product si8,si8 1x4096x3840x10240", "unit": "gpu",
           "flop": 322122547200, "runs": 480, "seconds": 0.0072, "about_seconds_left": 9}
        Réponse :
          {"ok": true, "model": "z-image", "stopped": false, "untimed": 0,
           "operations": [{"operation": "…", "unit": "gpu", "flop": 322122547200, "runs": 480, "seconds": 0.0072, "tflops": 44.7}, …]}

        seconds        : d'une opération seule, le moins de ses appels, ce qu'un appel coûte par lui-même retiré ; 0 sous ce
                         coût ("tflops" null) ; null, non chronométrée.
        refused        : sur une opération qui n'a pas pu l'être, pourquoi.

        Ctrl-C l'arrête à l'opération suivante, et de même un rendu, un rewrite ou un describe demandé entre-temps, qui
        passe devant ("stopped": true) : ce qui est chronométré est gardé, et le ceilings suivant reprend où il en était.

        ÉCHECS : usage (un argument), busy (un rendu en cours ou en attente, le rédacteur, un autre ceilings),
        nothing_rendered (aucun rendu depuis l'ouverture de l'app), link (la session avec l'autre Mac est coupée),
        engine_stopped.
        """),

        "witness": Page(en: """
        silicontrol witness

        Has this Mac slowed? The last render's heaviest operation on the GPU, timed again now, the way ceilings timed it, and
        compared with the seconds kept then: the same function, so what differs is the Mac (its heat, its frequency, its
        power), not the engine. Ask it right after the render, a Mac cools in seconds:
          silicontrol add --wait "…" && silicontrol witness && silicontrol trace
        trace then tells the Mac's slowdown ("mac") apart from the rest of each stage's gap, until the next render begins.

        The operation must have been timed before, by ceilings, on a rested Mac: timed right after a render, the kept seconds
        are a warm Mac's. What is kept does not change.

        Answer:
          {"ok": true, "model": "z-image", "operation": "gpu product si8,si8 1x4096x3840x10240", "kept_seconds": 0.0072,
           "seconds": 0.0079, "slowdown": 1.097, "after_seconds": 0.8, "thermal": "fair", "power": "AC"}

        slowdown       : "seconds" over "kept_seconds"; over 1, the Mac is slower than it was. A few percent are noise.
        after_seconds  : from the render's end to this command.
        thermal        : macOS's thermal state then: nominal, fair, serious or critical; "+lowpower" in Low Power Mode.
        power          : "AC" or "battery". Only seconds kept under the same power source are compared.

        It tells the Mac as it is once the render is over, not at each of its steps. On a Mac followed, its last render of yours, timed on that Mac.

        FAILURES: usage (an argument), busy (a render running or waiting, or asked meanwhile; the writer, a ceilings),
        nothing_rendered (no render since the app opened), untimed (none of the render's operations was timed under this
        power source: run ceilings first), link (the session with the other Mac is down), engine_stopped.
        """, fr: """
        silicontrol witness

        Ce Mac a-t-il ralenti ? L'opération du dernier rendu la plus lourde au GPU, rechronométrée maintenant, comme ceilings
        l'a fait, et comparée aux secondes gardées alors : la même fonction, donc ce qui diffère est le Mac (sa chaleur, sa
        fréquence, son alimentation), pas le moteur. À demander juste après le rendu, un Mac refroidit en quelques secondes :
          silicontrol add --wait "…" && silicontrol witness && silicontrol trace
        trace dit ensuite le ralentissement du Mac ("mac") à part du reste de l'écart de chaque étape, jusqu'au rendu suivant.

        L'opération doit avoir été chronométrée avant, par ceilings, sur un Mac reposé : chronométrées juste après un rendu,
        les secondes gardées sont celles d'un Mac chaud. Ce qui est gardé ne change pas.

        Réponse :
          {"ok": true, "model": "z-image", "operation": "gpu product si8,si8 1x4096x3840x10240", "kept_seconds": 0.0072,
           "seconds": 0.0079, "slowdown": 1.097, "after_seconds": 0.8, "thermal": "fair", "power": "AC"}

        slowdown       : "seconds" sur "kept_seconds" ; au-dessus de 1, le Mac est plus lent qu'il ne l'était. Quelques pour
                         cent sont du bruit.
        after_seconds  : de la fin du rendu à cette commande.
        thermal        : l'état thermique de macOS à ce moment : nominal, fair, serious ou critical ; "+lowpower" en mode
                         économie d'énergie.
        power          : "AC" ou "battery". Seules se comparent des secondes gardées sous la même source d'énergie.

        Il dit le Mac tel qu'il est une fois le rendu fini, pas à chacun de ses pas. Sur un Mac suivi, votre dernier rendu là-bas, chronométré sur ce Mac-là.

        ÉCHECS : usage (un argument), busy (un rendu en cours ou en attente, ou demandé entre-temps ; le rédacteur, un
        ceilings), nothing_rendered (aucun rendu depuis l'ouverture de l'app), untimed (aucune opération du rendu n'a été
        chronométrée sous cette source d'énergie : lancer ceilings d'abord), link (la session avec l'autre Mac est coupée),
        engine_stopped.
        """),

        "follow": Page(en: """
        silicontrol follow

        The app's events, live, until the queue is empty (at once if nothing runs:
        {"ok": true, "message": "nothing is running or waiting"}). To watch; to collect images,
        « wait ».

        LINES:
          {"type": "start", "job": "t3", …settings…}
          {"type": "stage", "job": "t3", "stage": "denoising", "batch_image": 1}
          {"type": "step", "job": "t3", "batch_image": 1, "step": 4, "steps_total": 8, "seconds": 5.8}
          {"type": "image", "image": "i7", …}           (as in « wait », without "path")
          {"type": "end", "job": "t3", "outcome": "done" | "stopped" | "removed" | "error"}   (+ "warnings", as in « wait »)
          A grid's cells come as any job's ("grid" and "cell" on their lines); no sheet is made (help sheet).
        VERDICT: {"ok": true, "message": "queue empty"}
        """, fr: """
        silicontrol follow

        Les évènements de l'app en direct, jusqu'à ce que la file soit vide (tout de suite si rien
        ne tourne : {"ok": true, "message": "nothing is running or waiting"}). Pour regarder ; pour
        récupérer des images, « wait ».

        LIGNES :
          {"type": "start", "job": "t3", …réglages…}
          {"type": "stage", "job": "t3", "stage": "denoising", "batch_image": 1}
          {"type": "step", "job": "t3", "batch_image": 1, "step": 4, "steps_total": 8, "seconds": 5.8}
          {"type": "image", "image": "i7", …}           (comme dans « wait », sans "path")
          {"type": "end", "job": "t3", "outcome": "done" | "stopped" | "removed" | "error"}   (+ "warnings", comme dans « wait »)
          Les cases d'une grille viennent comme tout travail ("grid" et "cell" sur leurs lignes) ; aucune planche n'est faite (help sheet).
        VERDICT : {"ok": true, "message": "queue empty"}
        Les textes "message" et "hint" suivent la langue de l'app ; ceux montrés ici sont les anglais.
        """),

        "errors": Page(en: """
        THE ERROR CODES ("error" in a verdict with "ok": false)

          app_not_running      the app cannot be reached, or quit before its verdict (exit 3)
                                                                           → silicontrol open
          app_not_answering    the app is open but takes no connection in 10 s (exit 3)
                                                                           → quit it and open it again
          app_not_found        « open » did not find the app (exit 3)       → build or install Siliconed.app
          usage                malformed command, option or argument (exit 2)
                                                                           → the prompt in quotes; help <command>
          prompt               {a|b} alternatives: a { never closed, a } alone, nested groups,
                               more than 64 combinations                   → help add (ALTERNATIVES)
          model                unknown or not installed model
                                                                           → "hint" lists the ready ones; models
          busy                 (install, set, uninstall, library) a render or an installation is
                               running; (crop) the crop editor is open; (rewrite, describe) an image renders or waits; (add, grid, vary) an installation is running;
                               (any) more than 8 connections still sending their command
                                                                           → wait, then retry
          library_absent       (add, grid, vary, again, uninstall, library move|home) the library is on a disk that is not connected
                                                                           → connect it, then retry
          lora                 LoRA not found for this model                → "hint" lists the compatible ones
          weights              a component's file the library does not hold, or a word that names several
                                                                           → "hint" lists them
          format               unreadable or out-of-bounds format; an edit beyond its model's area
                                                                           → WxH, P:Q@1K|2K|4K or P:Q@MP, sides ≥ 512, multiples of 16 (32: qwen-image-2.1, h3-image, h3)
          steps                a step count the model has no schedule for   → its "default_steps"
          guidance             --guidance on a model that does not guide    → leave it out ("default_guidance": null)
          edit                 --ref on a model without editing            → a model with "edit": true
          ref                  unreadable reference image, or image to describe → check the path
          img2img              (add, start-image) --image on a model that does not start from an image,
                               or a strength that leaves no step           → a model "start_image": true; a higher --strength
          strength             (add, start-image) --strength on a model that keeps its starting image whole (MiniMax H3)
                                                                           → leave it out
          last_image           (add) --last-image on a model that does not end on an image
                                                                           → a model "last_image": true
          no_start_image       (start-image --strength) the line holds no starting image
                                                                           → start-image <image|i7>
          solver               --solver on a model that walks Euler only
                                                                           → leave it out
          video_format         --video-format h264|prores on a model that makes no video
                                                                           → leave it out
          video_seconds        --seconds on a model that makes no video, or a length it does not make
                                                                           → one of its "video_seconds"
          workaround           --workaround on a model that offers none, or beside images or a
                               named subject                               → leave it out
          subject              a named subject: unknown, a name taken, a model that reads no
                               image, a grid citing one                    → help subjects
          grid                 an axis that does not read, two axes on one setting, a {…} group
                               on no axis, more than 64 cells              → help grid
          queue_full           64 jobs waiting, or no room for every alternative or cell
                                                                           → wait, then retry
          remote               (ask, uninstall legacy, library move|home) the window computes on another Mac, and
                               these act on this one, or are that Mac's own                               → Render › Compute On › This Mac
          link                 the session with the other Mac is down (whatever acts there); (compute, macs)
                               that Mac refused the session                → macs
          refused              (again, vary, enlarge, lab generate; add, grid on a Mac followed) the window, or that Mac, would
                               not do it, and says why in "message"
          nothing_written      (lab rewrite stop|back) no writer at work, or a prompt that is not the writer's
                                                                           → lab
          nothing_rendered     (ceilings, witness) no render yet in this session      → a render first
          untimed              (ceilings, witness) none of its operations was timed on this Mac → ceilings, then render again
          no_sound             (save) a .wav or an .m4a asked of an image, or of a silent video
                                                                           → a .png, or the video's own
          preset               (preset) no preset of that name, or a file that is not one → preset
          nothing_to_undo      (undo) nothing to undo, or to redo           → the window's own undo list
          crop                 (crop) a frame the image cannot give: it leaves the image, a side under 512 px, the whole
                               image, a proportion it cannot hold         → help crop
          cell                 (sheet) no cell of the series has a picture yet → wait for it
          unknown_mac          (macs, compute) no paired Mac of that name, or two → macs; the "id"
          bracket              (bracket) that knob has no ± under the current model and settings
                                                                           → help bracket
          image, role          (lab) no image of the line of that number, or no such role for it
                                                                           → lab
          window, snapshot     (snapshot) no window of that title or number is shown, or it could not be drawn, or drew empty
                                                                           → "hint" lists the windows
          download_required    (enlarge) macOS does not have Apple's enlargement model yet
                                                                           → enlarge <i7> --download
          download_failed      (enlarge --download) the enlargement model could not be downloaded
                                                                           → retry
          import_refused       (import) neither a LoRA nor a model of a supported family; the engine's own code
                               (file_missing…) when it has one             → help import
          library              (library) the library is already where you ask, or the engine refused the destination
                                                                           → "message"
          writer_absent        (rewrite, describe) no installed model carries a writer
                                                                           → install writer
          model_absent         (rewrite, describe) the writer is installed alone, and no image model
                               to write for                                → models
          writer_busy          (rewrite, describe) another rewrite or describe is under way
                                                                           → wait, then retry
          writer_failed        (rewrite, describe) the writer failed or wrote nothing → "message"
          cancelled            (rewrite, describe, lab rewrite, lab describe) stopped before its end
          prompt_too_long      (rewrite) the text is longer than the writer reads → shorten it
          stopped              (library move|home) the move was stopped in the app: the library stays where it was
          unreadable           (instructions) the --file cannot be read      → check the path
          unknown_job          this t… (or g…) does not exist in this session → status
          unknown_image        this i… is not in the history                → history
          write                folder or file cannot be written             → check the path
          render               (wait) a job did not finish                  → "outcome", "message" and "code" of each job
          render_already_running (measure) another program rendered on this Mac during the series → again, alone
          the engine's         its own codes, as "code" gives them (help wait): license_not_accepted, disk_full,
                               insufficient_memory, engine_stopped…         → "message"
          protocol, internal   should not happen                            → report it
        """, fr: """
        LES CODES D'ERREUR ("error" dans un verdict "ok": false)

          app_not_running      l'app est injoignable, ou a quitté avant son verdict (sortie 3)
                                                                           → silicontrol open
          app_not_answering    l'app ouverte ne prend pas la connexion en 10 s (sortie 3)
                                                                           → la quitter et la rouvrir
          app_not_found        « open » n'a pas trouvé l'app (sortie 3)     → construire ou installer Siliconed.app
          usage                commande, option ou argument mal formé (sortie 2)
                                                                           → le prompt entre guillemets ; help <commande>
          prompt               alternatives {a|b} : une { jamais fermée, une } seule, des groupes
                               imbriqués, plus de 64 combinaisons          → help add (ALTERNATIVES)
          model                modèle inconnu ou pas installé
                                                                           → "hint" liste les prêts ; models
          busy                 (install, set, uninstall, library) un rendu ou une installation
                               tourne ; (crop) l'éditeur de recadrage est ouvert ; (rewrite, describe) une image se rend ou attend ; (add, grid, vary) une installation tourne ;
                               (toutes) plus de 8 connexions qui envoient encore leur commande
                                                                           → attendre, puis réessayer
          library_absent       (add, grid, vary, again, uninstall, library move|home) la bibliothèque est sur un disque qui n'est pas branché
                                                                           → le brancher, puis réessayer
          lora                 LoRA introuvable pour ce modèle              → "hint" liste les compatibles
          weights              un fichier de composant que la bibliothèque n'a pas, ou un mot qui en désigne plusieurs
                                                                           → "hint" les liste
          format               format illisible ou hors bornes ; une édition au-delà de la surface de son modèle
                                                                           → WxH, P:Q@1K|2K|4K ou P:Q@MP, côtés ≥ 512, multiples de 16 (32 : qwen-image-2.1, h3-image, h3)
          steps                un nombre de pas sans calendrier pour ce modèle → son "default_steps"
          guidance             --guidance sur un modèle qui ne guide pas    → l'omettre ("default_guidance": null)
          edit                 --ref sur un modèle sans édition            → un modèle "edit": true
          ref                  image de référence, ou à décrire, illisible  → vérifier le chemin
          img2img              (add, start-image) --image sur un modèle qui ne part pas d'une image,
                               ou une force qui ne laisse aucun pas        → un modèle "start_image": true ; une --strength plus haute
          strength             (add, start-image) --strength sur un modèle qui garde son image de départ entière (MiniMax H3)
                                                                           → l'omettre
          last_image           (add) --last-image sur un modèle qui ne finit pas sur une image
                                                                           → un modèle "last_image": true
          no_start_image       (start-image --strength) la ligne ne tient aucune image de départ
                                                                           → start-image <image|i7>
          solver               --solver sur un modèle qui ne fait
                               qu'Euler                                    → le retirer
          video_format         --video-format h264|prores sur un modèle qui ne fait pas de vidéo
                                                                           → le retirer
          video_seconds        --seconds sur un modèle qui ne fait pas de vidéo, ou une durée qu'il ne fait pas
                                                                           → l'une de ses "video_seconds"
          workaround           --workaround sur un modèle qui n'en propose pas, ou avec des images
                               ou un sujet nommé                           → le retirer
          subject              un sujet nommé : inconnu, nom déjà pris, modèle qui ne lit pas
                               d'image, une grille qui en cite un          → help subjects
          grid                 un axe illisible, deux axes sur un même réglage, un groupe {…} sur
                               aucun axe, plus de 64 cases                 → help grid
          queue_full           64 travaux en attente, ou pas de place pour toutes les alternatives ou cases
                                                                           → wait, puis réessayer
          remote               (ask, uninstall legacy, library move|home) la fenêtre calcule sur un autre Mac, et
                               ces gestes sont ceux de ce Mac-ci, ou de l'autre  → Rendu › Calculer sur › Ce Mac
          link                 la session avec l'autre Mac est coupée (tout ce qui agit là-bas) ; (compute, macs)
                               ce Mac a refusé la session                  → macs
          refused              (again, vary, enlarge, lab generate ; add, grid sur un Mac suivi) la fenêtre, ou ce Mac, ne le
                               ferait pas, et dit pourquoi dans "message"
          nothing_written      (lab rewrite stop|back) aucun rédacteur au travail, ou un prompt qui n'est pas le sien
                                                                           → lab
          nothing_rendered     (ceilings, witness) aucun rendu encore dans la session → un rendu d'abord
          untimed              (ceilings, witness) aucune de ses opérations n'a été chronométrée sur ce Mac → ceilings, puis un rendu
          no_sound             (save) un .wav ou un .m4a demandé à une image, ou à une vidéo muette
                                                                           → un .png, ou celui de la vidéo
          preset               (preset) pas de préréglage de ce nom, ou un fichier qui n'en est pas un → preset
          nothing_to_undo      (undo) rien à annuler, ni à rétablir         → la liste d'annulation de la fenêtre
          crop                 (crop) un cadre que l'image ne peut pas donner : il sort de l'image, un côté sous 512 px, l'image
                               entière, une proportion qu'elle ne tient pas → help crop
          cell                 (sheet) aucune case de la série n'a encore d'image → l'attendre
          unknown_mac          (macs, compute) aucun Mac appairé de ce nom, ou deux → macs ; l'"id"
          bracket              (bracket) ce bouton n'a pas de ± sous le modèle et les réglages actuels
                                                                           → help bracket
          image, role          (lab) aucune image de la ligne de ce numéro, ou pas ce rôle pour elle
                                                                           → lab
          window, snapshot     (snapshot) aucune fenêtre de ce titre ou de ce numéro n'est affichée, ou elle n'a pas pu être dessinée, ou vide
                                                                           → "hint" liste les fenêtres
          download_required    (enlarge) macOS n'a pas encore le modèle d'agrandissement d'Apple
                                                                           → enlarge <i7> --download
          download_failed      (enlarge --download) le modèle d'agrandissement n'a pas pu être téléchargé
                                                                           → réessayer
          import_refused       (import) ni un LoRA ni un modèle d'une famille connue ; le code du moteur
                               (file_missing…) quand il en a un            → help import
          library              (library) la bibliothèque est déjà où on la demande, ou le moteur a refusé la destination
                                                                           → "message"
          writer_absent        (rewrite, describe) aucun modèle installé n'a de rédacteur
                                                                           → install writer
          model_absent         (rewrite, describe) le rédacteur est installé seul, sans modèle d'image
                               pour qui écrire                             → models
          writer_busy          (rewrite, describe) un autre rewrite ou describe est en cours
                                                                           → attendre, puis réessayer
          writer_failed        (rewrite, describe) le rédacteur a échoué ou n'a rien écrit → "message"
          cancelled            (rewrite, describe, lab rewrite, lab describe) arrêté avant sa fin
          prompt_too_long      (rewrite) le texte est plus long que ce que le rédacteur lit → le raccourcir
          stopped              (library move|home) le déplacement a été arrêté dans l'app : la bibliothèque reste où elle était
          unreadable           (instructions) le --file ne se lit pas       → vérifier le chemin
          unknown_job          ce t… (ou g…) n'existe pas dans cette session → status
          unknown_image        ce i… n'est pas dans l'historique            → history
          write                dossier ou fichier impossible à écrire       → vérifier le chemin
          render               (wait) un travail n'a pas fini               → "outcome", "message" et "code" de chaque travail
          render_already_running (measure) un autre programme a rendu sur ce Mac pendant la série → recommencer, seul
          ceux du moteur       ses propres codes, tels que "code" les donne (help wait) : license_not_accepted, disk_full,
                               insufficient_memory, engine_stopped…         → "message"
          protocol, internal   ne devrait pas arriver                       → le signaler
        """),

        "recipes": Page(en: """
        RECIPES

        One image, blocking, and its path:
          silicontrol add --wait --out out "a 30 year old woman posing in a library" 1024 7 \\
            | jq -r 'select(.type == "image") | .path'

        A pile of requests, then their files (only yours, even if others are waiting):
          P="a 30 year old woman posing in a library"
          a=$(silicontrol add "$P" 832x1216 42 | jq -r .job)
          b=$(silicontrol add --model qwen-image-2.1 "$P" 1024 42 | jq -r .job)
          c=$(silicontrol add --lora zimage-flat-color-v2-1:0.8 --steps 10 "$P" 1024 42 | jq -r .job)
          silicontrol wait $a $b $c --out out/pile | jq -r 'select(.type=="image") | .path'

        Sweep a LoRA strength (same seed: only the strength changes):
          for f in 0.4 0.7 1.0; do silicontrol add --lora zimage-flat-color-v2-1:$f "$P" 1024 42; done
          silicontrol wait --out out/sweep

        Several seeds of the same prompt: --batch (faster than separate requests):
          silicontrol add --batch 4 --wait --out out/seeds "$P" 1024 100

        Compare places at the same seed (one job per alternative, help add):
          silicontrol add --wait --out out/places "a 30 year old woman posing in a {library|greenhouse}" 512 42 \\
            | jq -r 'select(.type=="image") | .prompt + " → " + .path'

        The same, as a sheet: places in columns, two seeds in rows (help grid):
          silicontrol grid --x prompt --y seeds=2 --wait --out out/grid \\
            "a 30 year old woman posing in a {library|greenhouse}" 512 42 | jq -r 'select(.type=="sheet") | .path'

        A LoRA's strength against seeds, one sheet, without waiting:
          g=$(silicontrol grid --lora zimage-flat-color-v2-1 --x lora=0.4,0.7,1 --y seed=42,7 "$P" 1024 | jq -r .grid)
          silicontrol wait $g --out out/lora

        Edit the last image (model with "edit": true) — it becomes image 1:
          i=$(silicontrol history 1 | jq -r '.images[0].image')
          silicontrol add --wait --out out --model qwen-image-2.1 --ref "$i" "change her jacket to red"

        Edit by instruction with two images (help edit):
          silicontrol add --wait --out out --model qwen-image-2.1 --ref photo.png --ref dog.png \\
            "remove the second person from image 1 and put the dog of image 2 in her place" 42

        Stop everything: silicontrol clear
        """, fr: """
        RECETTES

        Une image, bloquante, et son chemin :
          silicontrol add --wait --out out "a 30 year old woman posing in a library" 1024 7 \\
            | jq -r 'select(.type == "image") | .path'

        Une pile de demandes, puis leurs fichiers (seulement les siens, même si d'autres attendent) :
          P="a 30 year old woman posing in a library"
          a=$(silicontrol add "$P" 832x1216 42 | jq -r .job)
          b=$(silicontrol add --model qwen-image-2.1 "$P" 1024 42 | jq -r .job)
          c=$(silicontrol add --lora zimage-flat-color-v2-1:0.8 --steps 10 "$P" 1024 42 | jq -r .job)
          silicontrol wait $a $b $c --out out/pile | jq -r 'select(.type=="image") | .path'

        Balayer une force de LoRA (même graine : seule la force change) :
          for f in 0.4 0.7 1.0; do silicontrol add --lora zimage-flat-color-v2-1:$f "$P" 1024 42; done
          silicontrol wait --out out/sweep

        Plusieurs graines d'un même prompt : --batch (plus rapide que des demandes séparées) :
          silicontrol add --batch 4 --wait --out out/seeds "$P" 1024 100

        Comparer des lieux à la même graine (un travail par alternative, help add) :
          silicontrol add --wait --out out/places "a 30 year old woman posing in a {library|greenhouse}" 512 42 \\
            | jq -r 'select(.type=="image") | .prompt + " → " + .path'

        La même chose en planche : les lieux en colonnes, deux graines en rangées (help grid) :
          silicontrol grid --x prompt --y seeds=2 --wait --out out/grid \\
            "a 30 year old woman posing in a {library|greenhouse}" 512 42 | jq -r 'select(.type=="sheet") | .path'

        La force d'une LoRA contre des graines, une planche, sans attendre :
          g=$(silicontrol grid --lora zimage-flat-color-v2-1 --x lora=0.4,0.7,1 --y seed=42,7 "$P" 1024 | jq -r .grid)
          silicontrol wait $g --out out/lora

        Éditer la dernière image (modèle "edit": true) — elle devient l'image 1 :
          i=$(silicontrol history 1 | jq -r '.images[0].image')
          silicontrol add --wait --out out --model qwen-image-2.1 --ref "$i" "change her jacket to red"

        Éditer par instruction avec deux images (help edit) :
          silicontrol add --wait --out out --model qwen-image-2.1 --ref photo.png --ref chien.png \\
            "remove the second person from image 1 and put the dog of image 2 in her place" 42

        Tout arrêter : silicontrol clear
        """),
    ]
}
