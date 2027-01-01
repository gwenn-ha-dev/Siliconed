// The help's pages of the settings and the window: set, Settings, the starting image, a bracket, the line, a snapshot, measure, open.

extension RemoteControlHelp {
    static let settingsPages: [String: Page] = [
        "open": Page(en: """
        silicontrol open

        Launches Siliconed.app in the background (without bringing it to the front) if it is not
        answering, then waits until it answers (30 s at most). No effect if it is already open.
        Every other command does this too when the app is not running: `open` is the way to do
        only that.

        Answer: {"ok": true, "message": "Siliconed open" | "Siliconed was already open", "socket": "<socket>"}
        Failures: app_not_found (the app cannot be found) · app_not_running (it does not
                  answer after 30 s). Exit 3.

        This command is handled by the client, not by the app.
        """, fr: """
        silicontrol open

        Lance Siliconed.app en arrière-plan (sans lui donner le premier plan) si elle ne répond pas,
        puis attend qu'elle réponde (30 s au plus). Sans effet si elle est déjà ouverte.
        Toute autre commande en fait autant quand l'app n'est pas ouverte : `open` sert à ne
        faire que cela.

        Réponse : {"ok": true, "message": "Siliconed open" | "Siliconed was already open", "socket": "<socket>"}
        Échecs  : app_not_found (l'app est introuvable) · app_not_running (elle ne répond
                  pas après 30 s). Sortie 3.

        Cette commande est traitée par le client, pas par l'app.
        """),

        "set": Page(en: """
        silicontrol set beta [OPTION on|off]
        silicontrol set neural-engine [on|off]
        silicontrol set save-images [FOLDER|off]
        silicontrol set updates [on|off]
        silicontrol set memory [GB|default]
        silicontrol set preview [on|off]
        silicontrol set debug-live [on|off]
        silicontrol set short-prompts [on|off]
        silicontrol set assistant [on|off]
        silicontrol set text-encoder [FILE]
        silicontrol set dit [FILE]
        silicontrol set vae [FILE]
        silicontrol set model [ID]
        silicontrol set steps [N|default]
        silicontrol set guidance [N|default]
        silicontrol set size [WxH|3:4@2K]
        silicontrol set seed [N|random|same]
        silicontrol set images [N]
        silicontrol set solver [NAME]
        silicontrol set lora [NAME STRENGTH|on|off|remove]

        Settings' switches, the line's « Preview every step », and two diagnoses the window has no switch for. Each goes through the
        function its switch calls, so the choice is written and the window follows, exactly as a click.

        BETA is the two switches of Settings › Advanced › Beta, off by default:
          size-scales       Size in Two Scales: the Size menu as a proportion, then 1K, 2K or 4K (3:4@2K, help add)
          negative-lora     LoRA strengths below 0, for "slider" LoRAs (--lora NAME:-0.5)
        "set beta" alone reads them; "set beta OPTION on|off" sets one (the setting's own name works too:
        size-in-two-scales, negative-lora-strengths). The effects are the switch's:
        turning Negative LoRA Strengths off brings the strengths already set back to 0.
        Like the switches, they wait for nothing and apply to what is queued next. They are this Mac's preferences; when
        the window computes on another Mac, its copy is set too. « status » gives them as "beta".

        NEURAL-ENGINE is a diagnosis, with no switch in the window: the engine alone gives the Neural Engine the work it
        does faster on this Mac, and « off » forbids it — for a Neural Engine a macOS update broke — until the app quits:
        the next launch allows it again. With it or without, a render's error stays at the reference's level.
        « on » or « off »; alone, it is read. It holds for what this Mac computes next: a render it lends to another Mac
        follows it, a render it borrows from another Mac follows that Mac's. « status » gives it as "neural_engine"; each
        image's line carries the Neural Engine's share of the render as "neural_engine" (0 to 1), absent when it was not used.

        SAVE-IMAGES is Settings › General's « Save Every Image To… », off by default: given a folder (relative to the current
        directory; one named "off" is ./off), each new image of the history — a render, a grid's cell, a crop, an
        enlargement — is also written there as a PNG with its prompt, seed and model, under its
        « save » name, never over another file. "off" turns it off; alone, it is read. The folder must exist ("write"
        otherwise): it is never created. This Mac's preference, whichever Mac computes.

        UPDATES is Settings › General › Updates' « Check at Launch », on by default: each launch asks GitHub for the number of
        the latest version — one request, nothing of the user's in it — and a newer one is said in a small panel, with its
        disk image and the site. Siliconed › Check for Updates… asks whatever it says. "on" or "off"; alone, it is read.

        MEMORY is Settings › Macs › This Mac's « Memory Limit »: B, the most the engine holds while it renders, in
        gigabytes (of 2³⁰ bytes). By default ¾ of the memory less 2 GB; it may be set from 4 GB to the memory less 4, or to
        what the GPU works on at most where that is less, and the default stays within it — a Mac of 8 GB has no choice, one of 16
        goes from 4 to 11; "range_bytes" says this Mac's. "default" gives the default back; alone, it is read. A
        render never goes past it: more lets larger images and models run whole, less leaves more to the other apps. The
        engine's next process takes it; a render under way keeps the B it began under. « status » gives it as "memory".

        PREVIEW is the line's « Preview every step », on by default: the canvas shows the image taking shape after each step;
        it does not change the image. "on" or "off"; alone, it is read. It is the window's, for the session (this Mac's, or the
        Mac it computes on), and applies to the renders queued next; « add --preview » and « --no-preview » still decide for one job.

        DEBUG-LIVE is a diagnosis, with no switch in the window, off at every launch and never kept: the renders asked from then
        on record their trace — each DiT step's units, busy and idle and where, step by step; the text encoder's and the
        decoder's calls; each engine stage's opening and close, piece by piece. « trace » reads it; « status » gives each
        step's busy fractions. Off, nothing of it is recorded. It is read as a render is asked: turned on during one, it
        records from the next. This Mac's, for what it computes.

        SHORT-PROMPTS is « Write Out Short Prompts », on by default: a model that reads only a detailed description of the
        whole image has a prompt shorter than its threshold written out by the writer first, under Siliconed's instruction
        for that model, as its render's first stage (« writing » in « status »); the image keeps the prompt typed, and the
        one written beside it ("model_prompt"). Off, a prompt under the model's floor is refused, one between the floor and
        the threshold rendered as typed. "on" or "off"; alone, it is read. This Mac's preference, for the renders queued next;
        a Mac followed goes by its own.

        ASSISTANT is Settings › General's Assistant, off by default: its button and ⌘K, where a writer is installed. « ask » does the
        same from here, on or off.

        TEXT-ENCODER, DIT and VAE are the menus of the line: the file the window's model reads that component from, among those
        the library holds, whatever their formats — any mix renders. FILE is a file's name ("components" of « models »), its
        name without the extension, its "place", or a format (int8, bf16…) when one file alone is in it. Alone, it is read,
        with the "files" there are. Kept for the model; a render already queued keeps its own. An imported model is its own DiT.

        MODEL, STEPS, GUIDANCE, SIZE, SEED, IMAGES, SOLVER and LORA are the line's settings, set without a render: the window's
        next « Generate » takes them, and they are kept for the model as a click's are. Each alone is read.
          set model ID            an installed model, by its id ("models")
          set steps N|default     1 to 50; default: the model's own count
          set guidance N|default  1 to 10, on a model that guides
          set size WxH            or a proportion and a resolution (3:4@2K), or megapixels (21:9@1.5); refused during an edit
          set seed N|random       N, kept from render to render; random: a seed drawn for each (null when read)
          set seed same           the seed of the image shown, kept
          set images N            1 to 8 images: consecutive seeds
          set solver NAME         euler, and on the models that offer them euler-ancestral, dpmpp-2m, unipc
          set lora NAME 0.8       its strength, the LoRA added to the stack if it is not there; on, off: its switch; remove: its ✕

        Answer: {"ok": true, "option": "size-scales", "enabled": true, "previous": false,
                 "beta": {"size_scales": true, "negative_lora": false}}
                {"ok": true, "neural_engine": true, "previous": false}
                {"ok": true, "save_images": "/Users/me/Pictures/Siliconed", "previous": null}
                {"ok": true, "updates": false, "previous": true}
                {"ok": true, "memory": {"budget_bytes": 12884901888, "chosen": true, …}, "previous": {…}}
                {"ok": true, "preview": false, "previous": true}
                {"ok": true, "debug_live": true, "previous": false}
                {"ok": true, "short_prompts": false, "previous": true}
                {"ok": true, "model": "krea2", "vae": {"file": "my_vae.safetensors", "format": "fp32", "place": "…"}, "previous": {…}, "files": […]}
                {"ok": true, "steps": 12, "previous": 8}
                {"ok": true, "loras": [{"lora": "incase", "strength": 0.8, "on": true}]}
        FAILURES: usage (set alone or an unknown subcommand, the message gives every usage; an unknown Beta option, "hint"
        lists them; neural-engine, updates, preview, debug-live, short-prompts or assistant other than on, off; a memory out of this Mac's range), write
        (save-images: not a folder), weights (no such file, or several), model, format, guidance, solver, lora (what the
        model does not offer).
        """, fr: """
        silicontrol set beta [OPTION on|off]
        silicontrol set neural-engine [on|off]
        silicontrol set save-images [FOLDER|off]
        silicontrol set updates [on|off]
        silicontrol set memory [Go|default]
        silicontrol set preview [on|off]
        silicontrol set debug-live [on|off]
        silicontrol set short-prompts [on|off]
        silicontrol set assistant [on|off]
        silicontrol set text-encoder [FILE]
        silicontrol set dit [FILE]
        silicontrol set vae [FILE]
        silicontrol set model [ID]
        silicontrol set steps [N|default]
        silicontrol set guidance [N|default]
        silicontrol set size [WxH|3:4@2K]
        silicontrol set seed [N|random|same]
        silicontrol set images [N]
        silicontrol set solver [NAME]
        silicontrol set lora [NAME STRENGTH|on|off|remove]

        Les interrupteurs des Réglages, l'« Aperçu à chaque pas » de la ligne, et deux diagnostics sans interrupteur dans la fenêtre. Chacun
        passe par la fonction que son interrupteur appelle : le choix est écrit et la fenêtre suit, exactement comme un clic.

        BETA, ce sont les deux interrupteurs de Réglages › Avancé › Bêta, éteints par défaut :
          size-scales       Taille en deux échelles : le menu Taille en proportion, puis 1K, 2K ou 4K (3:4@2K, help add)
          negative-lora     forces de LoRA sous 0, pour les LoRA « curseur » (--lora NOM:-0.5)
        « set beta » seul les lit ; « set beta OPTION on|off » en règle une (le nom du réglage marche aussi :
        size-in-two-scales, negative-lora-strengths). Les effets sont ceux de l'interrupteur : éteindre
        Negative LoRA Strengths ramène à 0 les forces déjà réglées. Comme les interrupteurs, elles
        n'attendent rien et valent pour ce qui se met en file ensuite. Ce sont les préférences de ce Mac ; quand la fenêtre
        calcule sur un autre, sa copie est réglée aussi. « status » les donne sous "beta".

        NEURAL-ENGINE est un diagnostic, sans interrupteur dans la fenêtre : le moteur seul confie au Neural Engine le
        travail qu'il fait plus vite sur ce Mac, et « off » l'interdit — pour un Neural Engine qu'une mise à jour de macOS
        aurait cassé — jusqu'à la fermeture de l'app : le lancement suivant l'autorise de nouveau. Avec ou sans lui,
        l'erreur d'un rendu reste au niveau de la référence. « on » ou « off » ; seul, il est lu. Il vaut pour ce que ce
        Mac calcule ensuite : un rendu qu'il prête à un autre Mac le suit, un rendu qu'il emprunte à un autre Mac suit
        celui de cet autre Mac. « status » le donne sous "neural_engine" ; la ligne de chaque image porte la part du Neural
        Engine dans le rendu, "neural_engine" (0 à 1), absente s'il n'a pas servi.

        SAVE-IMAGES, c'est « Enregistrer chaque image dans… » de Réglages › Général, éteint par défaut : avec un dossier
        (relatif au répertoire courant ; un dossier nommé « off » s'écrit ./off), chaque image nouvelle de l'historique — un
        rendu, la case d'une grille, un recadrage, un agrandissement — s'y écrit
        aussi en PNG avec son prompt, sa graine et son modèle, sous son nom de « save », jamais sur un autre fichier. « off »
        l'éteint ; seul, il est lu. Le dossier doit exister (sinon « write ») : il n'est jamais créé. Préférence de ce Mac,
        quel que soit le Mac qui calcule.

        UPDATES, c'est « Vérifier au lancement » de Réglages › Général › Mises à jour, allumé par défaut : chaque lancement
        demande à GitHub le numéro de la dernière version — une requête, rien de l'utilisateur dedans — et une version plus
        récente se dit dans un petit panneau, avec son image disque et le site. Siliconed › Rechercher les mises à jour…
        demande quoi qu'il dise. « on » ou « off » ; seul, il est lu.

        MEMORY, c'est « Limite de mémoire » de Réglages › Mac › Ce Mac : B, le plus que le moteur tient pendant un rendu,
        en gigaoctets (de 2³⁰ octets). Par défaut ¾ de la mémoire moins 2 Go ; il se règle de 4 Go à la mémoire moins 4, ou à ce
        que le GPU peut prendre au plus si c'est moins, et le défaut y reste — un Mac de 8 Go n'a pas le choix, un de 16 va de
        4 à 11 ; "range_bytes" dit celle de ce Mac. « default » rend le défaut ; seul, il est lu. Un rendu ne le
        dépasse jamais : plus laisse des images et des modèles plus grands tourner entiers, moins en laisse aux autres apps.
        Le processus suivant du moteur le prend ; un rendu en cours garde le B sous lequel il a commencé. « status » le donne
        en "memory".

        PREVIEW, c'est l'« Aperçu à chaque pas » de la ligne, allumé par défaut : le canevas montre l'image qui se forme
        après chaque pas ; il ne change pas l'image. « on » ou « off » ; seul, il est lu. Il est à la fenêtre, pour la session
        (ce Mac, ou le Mac sur lequel elle calcule), et vaut pour les rendus mis en file ensuite ; « add --preview » et
        « --no-preview » décident toujours pour un job.

        DEBUG-LIVE est un diagnostic, sans interrupteur dans la fenêtre, éteint à chaque lancement et jamais gardé : les rendus
        demandés ensuite enregistrent leur trace — les unités de chaque pas du DiT, occupées et à l'arrêt et où, étape par
        étape ; les appels de l'encodeur de texte et du décodeur ; l'ouverture et la fermeture de chaque étage du moteur,
        morceau par morceau. « trace » la lit ; « status » donne les parts occupées de chaque pas. Éteint, rien n'en est
        enregistré. Il se lit quand un rendu est demandé : allumé pendant l'un, il enregistre à partir du suivant. Celui de
        ce Mac, pour ce qu'il calcule.

        SHORT-PROMPTS, c'est « Écrire les prompts courts », allumé par défaut : un modèle qui ne lit qu'une description
        détaillée de toute l'image a un prompt plus court que son seuil écrit d'abord par le rédacteur, sous la consigne de
        Siliconed pour ce modèle, comme premier étage de son rendu (« writing » dans « status ») ; l'image garde le prompt
        tapé, et l'écrit à côté ("model_prompt"). Éteint, un prompt sous le plancher du modèle est refusé, un prompt entre
        le plancher et le seuil rendu tel que tapé. « on » ou « off » ; seul, il est lu. Une préférence de ce Mac, pour les
        rendus mis en file ensuite ; un Mac suivi s'en tient à la sienne.

        ASSISTANT est l'Assistant de Réglages › Général, éteint par défaut : son bouton et ⌘K, là où un rédacteur est installé.
        « ask » fait de même d'ici, allumé ou éteint.

        TEXT-ENCODER, DIT et VAE sont les menus de la ligne : le fichier où le modèle de la fenêtre lit ce composant, parmi ceux de
        la bibliothèque, quel que soit leur format — tout mélange se rend. FILE est le nom d'un fichier ("components" de
        « models »), ce nom sans son extension, sa "place", ou un format (int8, bf16…) quand un seul fichier y est. Seul, il est
        lu, avec les "files" qu'il y a. Gardé pour le modèle ; un rendu déjà en file garde les siens. Un modèle importé est son
        propre DiT.

        MODEL, STEPS, GUIDANCE, SIZE, SEED, IMAGES, SOLVER et LORA sont les réglages de la ligne, posés sans rendu : le prochain
        « Générer » de la fenêtre les prend, et ils se gardent pour le modèle comme ceux d'un clic. Chacun, seul, se lit.
          set model ID            un modèle installé, par son id (« models »)
          set steps N|default     de 1 à 50 ; default : le nombre du modèle
          set guidance N|default  de 1 à 10, sur un modèle qui guide
          set size LxH            ou une proportion et une résolution (3:4@2K), ou des mégapixels (21:9@1.5) ; refusé pendant une édition
          set seed N|random       N, gardée d'un rendu à l'autre ; random : une graine tirée pour chacun (null à la lecture)
          set seed same           la graine de l'image montrée, gardée
          set images N            de 1 à 8 images : des graines de suite
          set solver NOM          euler, et sur les modèles qui les offrent euler-ancestral, dpmpp-2m, unipc
          set lora NOM 0.8        sa force, la LoRA ajoutée à la pile si elle n'y est pas ; on, off : son interrupteur ; remove : son ✕

        Réponse : {"ok": true, "option": "size-scales", "enabled": true, "previous": false,
                   "beta": {"size_scales": true, "negative_lora": false}}
                  {"ok": true, "neural_engine": true, "previous": false}
                  {"ok": true, "save_images": "~/Pictures/Siliconed", "previous": null}
                  {"ok": true, "updates": false, "previous": true}
                  {"ok": true, "memory": {"budget_bytes": 12884901888, "chosen": true, …}, "previous": {…}}
                  {"ok": true, "preview": false, "previous": true}
                  {"ok": true, "debug_live": true, "previous": false}
                  {"ok": true, "short_prompts": false, "previous": true}
                  {"ok": true, "model": "krea2", "vae": {"file": "my_vae.safetensors", "format": "fp32", "place": "…"}, "previous": {…}, "files": […]}
                {"ok": true, "steps": 12, "previous": 8}
                {"ok": true, "loras": [{"lora": "incase", "strength": 0.8, "on": true}]}
        ÉCHECS : usage (set seul ou une sous-commande inconnue, le message donne tous les usages ; une option Bêta inconnue,
        "hint" les liste ; neural-engine, updates, preview, debug-live, short-prompts ou assistant autre que on, off ; une mémoire hors de la plage de ce
        Mac), write (save-images : pas un dossier), weights (aucun fichier de ce nom, ou plusieurs), model, format, guidance,
        solver, lora (ce que le modèle n'offre pas).
        """),

        "settings": Page(en: """
        silicontrol settings [general|macs|writer|advanced]

        Siliconed › Settings… (⌘,), opened on one of its four panes: general (where the library is, Save Every Image To…, Assistant, Check at Launch),
        macs (this Mac — Memory Limit, Compiled for This Mac —, the other Macs), writer (the assistant's preferences,
        the writer's instructions), advanced (Command Line, Beta).
        Without a pane, the one last shown. The window comes forward as the menu brings it; nothing in it changes.

          silicontrol settings macs

        Answer: {"ok": true, "settings": {"pane": "macs"}}
        What the panes set, commands set: set (beta, save-images, updates, memory), library, macs, compute, instructions.
        Allowed while the window computes on another Mac: Settings are this Mac's.
        FAILURES: usage (a pane that does not read).
        """, fr: """
        silicontrol settings [general|macs|writer|advanced]

        Siliconed › Réglages… (⌘,), ouvert sur l'un de ses quatre volets : general (Général : où est la bibliothèque,
        Enregistrer chaque image dans…, Assistant, Vérifier au lancement), macs (Mac : ce Mac — Limite de mémoire, Compilé pour ce Mac —, les autres Mac),
        writer (Rédacteur : les préférences de l'assistant, les consignes du rédacteur), advanced (Avancé : Ligne de commande, Bêta). Sans volet, le dernier montré. La fenêtre
        passe devant comme le menu l'amène ; rien n'y change.

          silicontrol settings macs

        Réponse : {"ok": true, "settings": {"pane": "macs"}}
        Ce que règlent les volets, des commandes le règlent : set (beta, save-images, updates, memory), library, macs, compute, instructions.
        Permis quand la fenêtre calcule sur un autre Mac : les Réglages sont ceux de ce Mac.
        ÉCHECS : usage (un volet qui ne se lit pas).
        """),

        "start-image": Page(en: """
        silicontrol start-image [<image|i7>] [--strength S]
        silicontrol start-image --remove

        THE STARTING IMAGE (img2img) — an image of the line given the start's role (« Start From This
        Image », or « lab role N start »), and its strength, a setting of the line. Only for a model that
        starts from an image ("start_image": true in « models »: Z-Image, Anima, Krea 2, MOSS-Image,
        Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B). Qwen-Image-2.1 edits by reference instead (--ref, help edit). MiniMax H3 takes it as the video's
        first frame: fitted to the format, held at every step, every step run — its strength is not read.
        It ends on another image too, its last frame (« End On This Image », « lab role N end », add
        --last-image): with the start, the video goes from one to the other; alone, it ends there. The
        line's "last_image": {"name", "width", "height", "used"}, or null.

          start-image                  what the line holds
          start-image IMAGE|i7         brings an image into the lab as the start (a file, or an image of the
                                       history): the next renders start from it. The size is set to the model's format
                                       nearest its proportions, at the line's scale — and stays free.
                                       With i7, what Retouch › Start From This Image does, on the image looked at.
          … --strength S               with it, its strength; alone, retouches the one carried
          start-image --remove         takes it out: the next renders start from noise

        THE STRENGTH is diffusers' strength: how far the render moves away from the image. 0.65 or 65%,
        above 0 and at most 1: low keeps its composition and colours, 1 ignores it. It counts in steps:
        at 8 steps, 0.65 redraws 6 of them (0.63 and 0.74 too). Default: Krea 2,
        Ideogram 4.6, FLUX.2 klein 4B and FLUX.2 klein 9B 0.65, Z-Image and Anima 0.75, MOSS-Image 0.80. A strength that redraws every step (at 8 steps, above 0.875)
        starts from noise alone: the image is ignored ("image_ignored": true), the render goes on.
        Kept in hundredths: the PNG writes it ("Denoising strength"), the line shows it again with the image — the
        image itself is not in the file.

        ANSWER
          {"ok": true, "rack": {"model": "z-image", "width": 1024, "height": 1024, …,
            "start_image": {"name": "photo.png", "width": 3024, "height": 4032, "strength": 0.65,
                            "used": true, "redrawn_steps": 6, "of_steps": 8, "image_ignored": false}}}
          "start_image": null when the line holds none; "used": false when the line's model does not
          start from an image (it is then dropped at the next change of model). « status » says the same.

        FAILURES: img2img (the line's model does not start from an image), no_start_image (--strength
        alone, with no image carried), ref (unreadable or missing image), unknown_image, usage.
        On a Mac followed (Compute On), the same: the image goes to the other Mac with each render, an image of its
        history (i7) by its number.
        """, fr: """
        silicontrol start-image [<image|i7>] [--strength S]
        silicontrol start-image --remove

        L'IMAGE DE DÉPART (img2img) — une image de la ligne à qui on donne le rôle de départ (« Partir de
        cette image », ou « lab role N start »), et sa force, un réglage de la ligne. Seulement pour un modèle
        qui part d'une image ("start_image": true dans « models » : Z-Image, Anima, Krea 2, MOSS-Image,
        Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B). Qwen-Image-2.1 édite par référence à la place (--ref, help edit). MiniMax H3 la prend comme
        première image de la vidéo : ajustée au format, tenue à chaque pas, tous les pas faits — sa force
        n'est pas lue. Il finit aussi sur une autre image, sa dernière (« Finir sur cette image », « lab role
        N end », add --last-image) : avec le départ, la vidéo va de l'une à l'autre ; seule, elle y finit.
        Le "last_image" de la ligne : {"name", "width", "height", "used"}, ou null.

          start-image                  ce que la ligne tient
          start-image IMAGE|i7         met une image dans la ligne comme départ (un fichier, ou une image de
                                       l'historique) : les rendus suivants partent d'elle. La taille prend le format du
                                       modèle le plus proche de ses proportions, à l'échelle de la ligne —
                                       et reste libre. Avec i7, ce que fait Retoucher › Partir de cette image
                                       sur l'image regardée.
          … --strength S               avec elle, sa force ; seul, retouche celle de l'image portée
          start-image --remove         la retire : les rendus suivants partent du bruit

        LA FORCE est la strength de diffusers : jusqu'où le rendu s'éloigne de l'image. 0.65 ou 65%,
        au-dessus de 0 et au plus 1 : basse, elle garde sa composition et ses couleurs ; 1 l'ignore. Elle
        compte en pas : à 8 pas, 0.65 en redessine 6 (0.63 et 0.74 aussi). Défaut : Krea 2,
        Ideogram 4.6, FLUX.2 klein 4B et FLUX.2 klein 9B 0.65, Z-Image et Anima 0.75, MOSS-Image 0.80. Une force qui redessine tous les pas (à 8 pas, au-delà de 0.875)
        part du bruit seul : l'image est ignorée ("image_ignored": true), le rendu se fait quand même.
        Gardée au centième : le PNG l'écrit ("Denoising strength"), la ligne la remontre avec l'image — l'image
        elle-même n'est pas dans le fichier.

        RÉPONSE
          {"ok": true, "rack": {"model": "z-image", "width": 1024, "height": 1024, …,
            "start_image": {"name": "photo.png", "width": 3024, "height": 4032, "strength": 0.65,
                            "used": true, "redrawn_steps": 6, "of_steps": 8, "image_ignored": false}}}
          "start_image" : null quand la ligne n'en tient pas ; "used": false quand le modèle de la ligne ne
          part pas d'une image (elle part alors au prochain changement de modèle). « status » dit pareil.

        ÉCHECS : img2img (le modèle de la ligne ne part pas d'une image), no_start_image (--strength seul,
        sans image portée), ref (image illisible ou absente), unknown_image, usage.
        Sur un Mac suivi (Calculer sur), pareil : l'image part vers l'autre Mac avec chaque rendu, une image de son
        historique (i7) par son numéro.
        """),

        "bracket": Page(en: """
        silicontrol bracket solver|guidance|seed|dit|start|loras [VALUES|off]
        silicontrol bracket lora <name> [VALUES|off]
        silicontrol bracket close

        A click on a knob's yellow ± (or right-click › « Bracket… »): its bubble opens beside it, with the values the knob would
        take (three around the current one to begin with) — the window's own bubble, to be read or captured; nothing varies
        until it is committed there. start: the starting image's strength; loras: the LoRA
        stack's « Compare LoRAs… »; lora <name>: one LoRA's strength, by its name in the stack as the line's "loras" print it (start-image, reuse).
        dit opens the panel of every setting, where its files are.
        close: the bubble closed, the values as they were. 
        VALUES: the bubble's « Bracket » with these values, its bubble unopened: the window's next « Generate » makes the series.
        Two values or more, a comma between, no space: guidance 2,3,4 · seed 7,8,42 · dit int8,bf16 · start 0.45,0.6 · solver euler,unipc · loras none,flat,ink ·
        lora incase 0.4,0.8. off: the axis taken away, its ✕. grid makes a series and renders it (help grid).

          silicontrol bracket solver
          silicontrol bracket lora incase
          silicontrol bracket close

        Answer: {"ok": true, "bracketing": "solver"}   ("bracketing": null after close)
                {"ok": true, "bracketing": null, "bracketed": "guidance", "series": {"x": "guidance=2,3,4", "y": null, "excess": [], "renders": 3}}
        FAILURES: usage, lora (no LoRA of that name in the stack: the names it holds are listed), bracket (no ± that would open
        under the current model and settings: no starting image, nothing to compare, a LoRA off).
        """, fr: """
        silicontrol bracket solver|guidance|seed|dit|start|loras [VALEURS|off]
        silicontrol bracket lora <nom> [VALEURS|off]
        silicontrol bracket close

        Un clic sur le ± jaune d'un réglage (ou clic droit › « Bracketer… ») : sa bulle s'ouvre à côté, avec les valeurs que
        prendrait le réglage (trois autour de l'actuelle pour commencer) — la bulle de la fenêtre elle-même, à lire ou à
        capturer ; rien ne varie avant qu'on la valide. start : la force de l'image de
        départ ; loras : « Comparer des LoRA… » de la pile ; lora <nom> : la force d'une LoRA, par son nom dans la pile tel que
        l'écrivent les "loras" de la ligne (start-image, reuse). dit ouvre le panneau de tous les réglages, où sont ses fichiers. close : la bulle fermée, les valeurs comme avant. 
        VALEURS : le « Bracketer » de la bulle avec ces valeurs, sans l'ouvrir : le prochain « Générer » de la fenêtre fait la
        série. Deux valeurs ou plus, une virgule entre elles, sans espace : guidance 2,3,4 · seed 7,8,42 · dit int8,bf16 ·
        start 0.45,0.6 · solver euler,unipc ·
        loras none,flat,ink · lora incase 0.4,0.8. off : l'axe retiré, son ✕. grid fait une
        série et la rend (help grid).

          silicontrol bracket solver
          silicontrol bracket lora incase
          silicontrol bracket close

        Réponse : {"ok": true, "bracketing": "solver"}   ("bracketing" : null après close)
                  {"ok": true, "bracketing": null, "bracketed": "guidance", "series": {"x": "guidance=2,3,4", "y": null, "excess": [], "renders": 3}}
        ÉCHECS : usage, lora (aucune LoRA de ce nom dans la pile : les noms qu'elle tient sont listés), bracket (aucun ± qui
        s'ouvrirait sous le modèle et les réglages du moment : pas d'image de départ, rien
        à comparer, une LoRA éteinte).
        """),

        "line": Page(en: """
        silicontrol line fold|unfold|write|new|resume|back|model|loras|steps|size|seed

        The line, over the foot of the image (in the middle of an empty window): its text, its source images, its settings said
        in words, « Generate ». It holds the recipe of what the window shows — an image, a render, a series —; changing anything
        (set, lab, preset, start-image…) begins a new image from it, which does not change. One is begun at a time: another
        replaces it, and undo brings it back. Looking at something else, it waits.
          unfold, fold   View › All Settings / Hide Settings (⌥⌘R): every setting in a panel beside the image, or gone
          a word         its own bubble, as a click on it: model (the menu of the models and the presets), loras, steps (with the
                         guidance and the solver), size, seed; with the panel shown, it lights its settings there instead
          write          the keyboard in its text (Return)
          new            Image › New Image (⌘N): a blank one — the last settings, no image, no text; one already begun waits
          resume         the new image begun, as it was left, as a click on its tile; none, a blank one
          back           « Back to Its Recipe »: the new image given up, the line is the recipe of what is shown again (undo undoes it)
        The line is brought back if the controls were hidden; the gallery and a comparison, which have none, are left for it.

        Answer: {"ok": true, "line": {"shown": true, "unfolded": false, "open": "size", "recipe_of": "i7", "new_image": false,
                                      "from": null, "waiting": false, "updates": null}}
          "open": null, no bubble; "unfolded": the panel is shown; "recipe_of": what the line is the recipe of (i7, t3, g2), null
          for a new image, whose "from" says what it was begun from; "waiting": a new image is begun, out of the line; "updates": the waiting render (t3) « lab generate » would take the place of. « status »
          gives the same "line".
        FAILURES: usage (a word that does not read), refused (back: no new image is begun in the line).
        """, fr: """
        silicontrol line fold|unfold|write|new|resume|back|model|loras|steps|size|seed

        La ligne, posée au pied de l'image (au milieu d'une fenêtre vide) : son texte, ses images sources, ses réglages dits en
        mots, « Générer ». Elle tient la recette de ce que la fenêtre montre — une image, un rendu, une série — ; changer quoi
        que ce soit (set, lab, preset, start-image…) commence une nouvelle image d'après elle, qui ne change pas. Il n'y en a
        qu'une à la fois : une autre la remplace, et undo la ramène. Quand on regarde autre chose, elle attend.
          unfold, fold   Présentation › Tous les réglages / Masquer les réglages (⌥⌘R) : tous les réglages dans un panneau à côté de
                         l'image, ou rangés
          un mot         sa bulle, comme un clic dessus : model (le menu des modèles et des presets), loras, steps (avec le
                         guidage et le solveur), size, seed ; le panneau montré, il y éclaire ses réglages à la place
          write          le clavier dans son texte (Retour)
          new            Image › Nouvelle image (⌘N) : une image vierge — les derniers réglages, aucune image, aucun texte ; celle qui
                         était commencée attend
          resume         la nouvelle image commencée, telle qu'on l'a laissée, comme un clic sur sa case ; sinon une image vierge
          back           « Revenir à sa recette » : la nouvelle image abandonnée, la ligne redevient la recette de ce qu'on regarde
                         (undo l'annule)
        La ligne revient si les commandes étaient masquées ; on quitte pour elle la pellicule ou une comparaison, qui n'en ont pas.

        Réponse : {"ok": true, "line": {"shown": true, "unfolded": false, "open": "size", "recipe_of": "i7", "new_image": false,
                                        "from": null, "waiting": false, "updates": null}}
          "open" : null, aucune bulle ; "unfolded" : le panneau est montré ; "recipe_of" : ce dont la ligne est la recette (i7, t3,
          g2), null pour une nouvelle image, dont "from" dit d'où elle part ; "waiting" : une nouvelle image est commencée, hors
          de la ligne ; "updates" : le rendu en attente (t3) dont « lab generate » prendrait la place. « status » donne la même "line".
        ÉCHECS : usage (un mot qui ne se lit pas), refused (back : aucune nouvelle image n'est commencée dans la ligne).
        """),

        "gesture": Page(en: """
        silicontrol gesture click X Y [--double] [--right]
        silicontrol gesture move X Y
        silicontrol gesture drag X Y X2 Y2
        silicontrol gesture scroll X Y DX DY
        silicontrol gesture pinch X Y SCALE [--hold]
        silicontrol gesture key NAME
        silicontrol gesture type TEXT
        silicontrol gesture watch SECONDS
        every one: [--command] [--shift] [--option] [--control] [--window W]

        What a hand does on a window, sent to it as the mouse's, the trackpad's and the keyboard's own events: whatever the user
        can do, a script can. Points are from the window's top left corner, title bar included; the pointer does not move. The
        window is the main one unless --window names another, as snapshot takes it (a bubble, a menu's sheet, Settings).
          scroll   pixels; a negative DY goes down
          pinch    2 spreads the fingers to twice their gap, 0.5 pinches them to half; --hold leaves them down
          key      space, return, escape, tab, delete, left, right, up, down, home, end, pageup, pagedown, or a character
                   (gesture key g --command --option: ⌥⌘G)
          watch    sends nothing: watches the main thread while a hand, or another command, acts (60 s at most)

        Answer, a second after the gesture:
          {"ok": true, "window": "Siliconed", "size": [1300, 803],
           "main_thread": {"longest_ms": 12, "late_turns": 0, "busy_ms": 140, "watched_ms": 1420},
           "shows": {"gallery": true, "image": "i7", "marked": 0, "thumbnail": 190, "scrolled": 640, "zoom": 1, "information": false}}
        shows: what the window shows then. longest_ms: the longest the window could not answer; late_turns: how many times it was more than a frame (17 ms).
        FAILURES: usage, window (no such window).
        """, fr: """
        silicontrol gesture click X Y [--double] [--right]
        silicontrol gesture move X Y
        silicontrol gesture drag X Y X2 Y2
        silicontrol gesture scroll X Y DX DY
        silicontrol gesture pinch X Y SCALE [--hold]
        silicontrol gesture key NAME
        silicontrol gesture type TEXT
        silicontrol gesture watch SECONDS
        tous : [--command] [--shift] [--option] [--control] [--window W]

        Ce que fait la main sur une fenêtre, envoyé en événements de la souris, du trackpad et du clavier : tout ce que peut
        l'utilisateur, un script le peut. Les points partent du coin haut gauche de la fenêtre, barre de titre comprise ; le
        pointeur ne bouge pas. La fenêtre est la principale, sauf si --window en nomme une autre, comme pour snapshot (une bulle,
        les Réglages).
          scroll   en pixels ; un DY négatif descend
          pinch    2 écarte les doigts au double, 0.5 les pince à la moitié ; --hold les laisse posés
          key      space, return, escape, tab, delete, left, right, up, down, home, end, pageup, pagedown, ou un caractère
                   (gesture key g --command --option : ⌥⌘G)
          watch    n'envoie rien : surveille le fil principal pendant qu'une main, ou une autre commande, agit (60 s au plus)

        Réponse, une seconde après le geste :
          {"ok": true, "window": "Siliconed", "size": [1300, 803],
           "main_thread": {"longest_ms": 12, "late_turns": 0, "busy_ms": 140, "watched_ms": 1420},
           "shows": {"gallery": true, "image": "i7", "marked": 0, "thumbnail": 190, "scrolled": 640, "zoom": 1, "information": false}}
        shows : ce que la fenêtre montre alors. longest_ms : le plus longtemps que la fenêtre n'a pas pu répondre ; late_turns : combien de fois plus d'une image (17 ms).
        ÉCHECS : usage, window (pas de telle fenêtre).
        """),
        "preset": Page(en: """
        silicontrol preset
        silicontrol preset save|use|remove NAME
        silicontrol preset rename NAME NEW
        silicontrol preset export NAME FILE.siliconedpreset
        silicontrol preset import FILE

        THE PRESETS — a line set up once and kept under a name: the model, the file of each component, the LoRAs and their
        strengths, the steps, the guidance, the solver, the size. Never the prompt, the seed nor an image. The window chooses one in
        the menu of the line's model, and manages them at the head of the panel of every setting (line unfold).

          preset                 those of this Mac, the one the line is set to ("preset"), and whether it was changed since
                                 ("retouched"); null for an image looked at whose settings are no preset's
          preset save NAME       the line as it stands, under NAME; a preset of that name is replaced
          preset use NAME        sets the line, a new image begun; the prompt, the images and the seed stay. A LoRA that is no longer in the library
                                 is left out
          preset remove NAME     deletes it
          preset export, import  as a file, to another Mac. An imported preset never replaces one of the same name (« Night 2 »),
                                 and changes nothing in the line

        A name is one preset's, whatever its capitals. Kept beside the library's settings, in presets.json. They are this Mac's,
        and serve on a Mac followed too.

        Answer: {"ok": true, "presets": [{"name": "Night", "model": "anima", "ready": true, "steps": 8, "solver": "euler",
                 "guidance": null, "width": 1024, "height": 1024, "loras": []}], "preset": "Night", "retouched": false}
        FAILURES: usage, preset (no preset of that name, or a file that is not one), write (the file cannot be written), refused
        (its model is not installed, the name is taken, the library's disk is away).
        """, fr: """
        silicontrol preset
        silicontrol preset save|use|remove NAME
        silicontrol preset rename NAME NEW
        silicontrol preset export NAME FILE.siliconedpreset
        silicontrol preset import FILE

        LES PRESETS — un montage fait une fois et gardé sous un nom : le modèle, le fichier de chaque composant, les LoRA et leurs
        forces, les pas, le guidage, le solveur, la taille. Jamais le prompt, la graine ni une image. La fenêtre en choisit un dans
        le menu du modèle de la ligne, et les gère en tête du panneau de tous les réglages (line unfold).

          preset                 ceux de ce Mac, celui sur lequel la ligne est réglée ("preset"), et s'il a été retouché depuis
                                 ("retouched") ; null pour une image regardée dont les réglages ne sont ceux d'aucun preset
          preset save NOM        la ligne telle qu'elle est, sous NOM ; un preset de ce nom est remplacé
          preset use NOM         règle la ligne, une nouvelle image commencée ; le prompt, les images et la graine restent. Une LoRA qui n'est plus dans la
                                 bibliothèque est laissée de côté
          preset remove NOM      le supprime
          preset export, import  en fichier, vers un autre Mac. Un preset importé n'en remplace jamais un du même nom
                                 (« Nuit 2 »), et ne change rien à la ligne

        Un nom est celui d'un seul preset, majuscules ou non. Gardés à côté des réglages de la bibliothèque, dans presets.json. Ils sont
        à ce Mac, et servent aussi sur un Mac suivi.

        Réponse : {"ok": true, "presets": [{"name": "Nuit", "model": "anima", "ready": true, "steps": 8, "solver": "euler",
                   "guidance": null, "width": 1024, "height": 1024, "loras": []}], "preset": "Nuit", "retouched": false}
        ÉCHECS : usage, preset (pas de preset de ce nom, ou un fichier qui n'en est pas un), write (le fichier ne s'écrit pas),
        refused (son modèle n'est pas installé, le nom est pris, le disque de la bibliothèque est absent).
        """),
        "information": Page(en: """
        silicontrol information on|off

        Window › Information (⌘I), over the image, blurred: how it was computed — a sentence, then each stage with its time, its
        memory and the unit that ran it, GPU or Neural Engine. During a render, the same for the one under way. What it was made
        from is the line's (help line). It stays from one image to the next. The figures themselves: help history, help trace.

        Answer: {"ok": true, "information": true, "image": "i7"}
        FAILURES: usage (neither on nor off), refused (no single image is shown: a comparison, a series, the gallery, a crop, an
        empty window).
        """, fr: """
        silicontrol information on|off

        Fenêtre › Informations (⌘I), par-dessus l'image floutée : comment elle a été calculée — une phrase, puis chaque étage avec
        son temps, sa mémoire et l'unité qui l'a calculé, GPU ou Neural Engine. Pendant un rendu, la même chose pour celui en
        cours. Ce dont elle est faite est dans la ligne (help line). Elles restent d'une image à l'autre. Les chiffres
        eux-mêmes : help history, help trace.

        Réponse : {"ok": true, "information": true, "image": "i7"}
        ÉCHECS : usage (ni on ni off), refused (pas une image seule à l'écran : une comparaison, une série, la pellicule, un
        recadrage, une fenêtre vide).
        """),
        "compare": Page(en: """
        silicontrol compare <i7> <i8> [i9 i10]
        silicontrol compare off

        The gallery's Compare on these images, two to four, wherever the window stands: beside each other, or two of them under
        the curtain when that is how the window last showed a pair. They stay selected, so that « Export » takes them all. off
        goes back to one image, as Esc. A render under way goes on, no longer followed. In the line's place the window says what
        changes from the older to the newer, and « Continue with This One » under each shows it alone, its recipe in the line.

        Answer: {"ok": true, "compared": ["i7", "i8"], "changes": [{"what": "prompt", "from": "black", "to": "yellow"},
                 {"what": "seed", "from": "Seed 7", "to": "Seed 8"}]}
          "compared": the older first. "changes", of two images: what their recipes differ by, as the window says it — prompt (only
          the words that change; null, none on that side), model, size, loras, steps, guidance, solver, weights, start, images,
          variation, seed. Empty: the same recipe at the same seed.
                {"ok": true, "compared": [], "image": "i8"}   (off)
        FAILURES: usage (one image, or more than four), unknown_image, refused (the same image twice).
        """, fr: """
        silicontrol compare <i7> <i8> [i9 i10]
        silicontrol compare off

        Le Comparer de la pellicule sur ces images, de deux à quatre, où que soit la fenêtre : côte à côte, ou deux d'entre
        elles sous le rideau si c'est ainsi que la fenêtre a montré la dernière paire. Elles restent choisies : « Exporter » les
        prend toutes. off revient à une seule image, comme Échap. Un rendu en cours continue, sans qu'on le suive.
        À la place de la ligne, la fenêtre dit ce qui change de la plus ancienne à la plus récente, et « Continuer avec celle-ci »
        sous chacune la montre seule, sa recette dans la ligne.

        Réponse : {"ok": true, "compared": ["i7", "i8"], "changes": [{"what": "prompt", "from": "black", "to": "yellow"},
                   {"what": "seed", "from": "Graine 7", "to": "Graine 8"}]}
          "compared" : la plus ancienne d'abord. "changes", pour deux images : ce qui sépare leurs recettes, comme la fenêtre le dit —
          prompt (les seuls mots qui changent ; null, aucun de ce côté), model, size, loras, steps, guidance, solver, weights,
          start, images, variation, seed. Vide : la même recette à la même graine.
                  {"ok": true, "compared": [], "image": "i8"}   (off)
        ÉCHECS : usage (une seule image, ou plus de quatre), unknown_image, refused (deux fois la même image).
        """),
        "zoom": Page(en: """
        silicontrol zoom in|out|fit|gallery

        View › Zoom In, Zoom Out, Zoom to Fit (⌘+ ⌘− ⌘0), on what the canvas shows. On a series' grid: its cells larger or
        smaller, or back to the size that fills the canvas, following the window again. Otherwise the chosen image: zoomed
        by 1.5 up to its pixels' limit, back towards fitted, or fitted. Out of the fitted image, and by « gallery », the gallery (⌥⌘G):
        every image of the session, the render under way and those that wait; in, or fit, back to the image. Where the menu item is greyed (nothing shown,
        the cells already filling the canvas), nothing changes and the answer says what is shown.

        Answer: {"ok": true, "image": "i7", "zoom": 1.5, "fits": false}
                {"ok": true, "grid": "g2", "cell": 275, "fits": false}   (a series shown; cell: a cell's side, in points)
                {"ok": true, "gallery": 12}   (the gallery open, and how many images it holds)
        FAILURES: usage (a step that does not read).
        """, fr: """
        silicontrol zoom in|out|fit|gallery

        Présentation › Zoom avant, Zoom arrière, Taille ajustée (⌘+ ⌘− ⌘0), sur ce que montre le canevas. Sur la grille d'une
        série : ses cases plus grandes ou plus petites, ou revenues à la taille qui remplit le canevas, qui suit de nouveau la
        fenêtre. Sinon l'image choisie : agrandie de 1,5 jusqu'à la limite de ses pixels, ramenée vers l'ajustée, ou ajustée.
        En deçà de l'image ajustée, et par « gallery », la pellicule (⌥⌘G) : toutes les images de la session, le rendu en cours
        et ceux qui attendent ; in, ou fit, revient à l'image.
        Là où l'article du menu est grisé (rien d'affiché, les cases remplissant déjà le canevas), rien ne
        change et la réponse dit ce qui est affiché.

        Réponse : {"ok": true, "image": "i7", "zoom": 1.5, "fits": false}
                  {"ok": true, "grid": "g2", "cell": 275, "fits": false}   (une série affichée ; cell : le côté d'une case, en points)
                  {"ok": true, "gallery": 12}   (la pellicule ouverte, et combien d'images elle tient)
        ÉCHECS : usage (un pas qui ne se lit pas).
        """),

        "snapshot": Page(en: """
        silicontrol snapshot <file.png> [--window WORD|N] [--appearance light|dark]

        One of the app's windows into a PNG: its frame, title bar and toolbar included, at the screen's scale (a Retina screen
        gives twice the points). When Siliconed may record the screen (System Settings › Privacy & Security), the window as
        the screen shows it, glass included, even behind another window ("source": "window_server"). Otherwise drawn by the
        app itself ("source": "app"): no permission, and it works from a session without a display (ssh); glass and
        materials come as their plain fill. The main window draws in layers the app cannot read back: without the permission
        it is refused (snapshot, with "window" and "windows" as an answer carries them), never written empty. The file is written where the command says, replacing one of the
        same name; .png is added when missing.

          silicontrol snapshot window.png                       # the main window
          silicontrol snapshot light.png --appearance light     # the same, in the light appearance, whatever the system's
          silicontrol snapshot machine.png --window Machine     # another window, by a word of its title
          silicontrol snapshot bubble.png --window 3            # or by its number in "windows" (a sheet, a popover: untitled)

        --appearance draws the window in that appearance and puts its own back: nothing stays changed. Shadows are never in it.
        Each window listed carries its "id", the window server's number: screencapture -l <id> captures it as the screen shows it.

        Answer: {"ok": true, "path": "/…/window.png", "window": "Siliconed", "pixels": [2960, 1880], "appearance": null,
                 "source": "app", "windows": [{"n": 1, "title": "Siliconed", "width": 1480, "height": 940, "main": true, "id": 412}, …]}
        FAILURES: usage, window (no window of that word or number is shown: the hint lists those that are), snapshot (the
        window could not be drawn, or the app's drawing of it is empty: the hint says how to capture it), write (the file
        could not be written).
        """, fr: """
        silicontrol snapshot <fichier.png> [--window MOT|N] [--appearance light|dark]

        Une des fenêtres de l'app dans un PNG : son cadre, sa barre de titre et sa barre d'outils compris, à l'échelle de
        l'écran (un écran Retina donne le double des points). Quand Siliconed peut enregistrer l'écran (Réglages Système ›
        Confidentialité et sécurité), la fenêtre telle que l'écran la montre, verre compris, même derrière une autre
        ("source": "window_server"). Sinon dessinée par l'app elle-même ("source": "app") : aucune autorisation, et la
        commande marche depuis une session sans écran (ssh) ; verre et matériaux viennent en aplat. La fenêtre principale se
        dessine en calques que l'app ne relit pas : sans l'autorisation elle est refusée (snapshot, avec "window" et "windows" comme une réponse les porte), jamais écrite vide. Le
        fichier est écrit où la commande le dit, en remplaçant celui du même nom ; .png est ajouté s'il manque.

          silicontrol snapshot fenetre.png                      # la fenêtre principale
          silicontrol snapshot clair.png --appearance light     # la même, en apparence claire, quelle que soit celle du système
          silicontrol snapshot machine.png --window Machine     # une autre fenêtre, par un mot de son titre
          silicontrol snapshot bulle.png --window 3             # ou par son numéro dans "windows" (une feuille, une bulle : sans titre)

        --appearance dessine la fenêtre dans cette apparence et lui rend la sienne : rien ne reste changé. Jamais d'ombre.
        Chaque fenêtre listée porte son "id", le numéro du serveur de fenêtres : screencapture -l <id> la capture telle que l'écran la montre.

        Réponse : {"ok": true, "path": "/…/fenetre.png", "window": "Siliconed", "pixels": [2960, 1880], "appearance": null,
                   "source": "app", "windows": [{"n": 1, "title": "Siliconed", "width": 1480, "height": 940, "main": true, "id": 412}, …]}
        ÉCHECS : usage, window (aucune fenêtre de ce mot ou de ce numéro n'est affichée : l'indice liste celles qui le sont),
        snapshot (la fenêtre n'a pas pu être dessinée, ou le dessin de l'app est vide : l'indice dit comment la capturer),
        write (le fichier n'a pas pu être écrit).
        """),

        "measure": Page(en: """
        silicontrol measure [--model ID] [--size 512|1024|WxH] [--renders N] [--seed S] [--prompt TEXT]…
                            [--ref IMAGE]… [--tsv FILE] [--out DIR] [--settle SECONDS] [--tag TEXT] [-- add options]

        Repeats our timings and peaks on your Mac, with this app alone: a series of renders, each timed
        from the request to the PNG, the app's peak memory sampled while it renders, the pixels hashed.
        Defaults: z-image, 1024x1024, 3 renders, seed 42, "a 30 year old woman posing in a library",
        15 s of rest first. --size is read as « add » reads a size (832x1216, 832 × 1216, 1024 a square); whether
        the model renders it, the app says at the first render.

        The series: the queue must be idle (else "busy"); a load render (the weights come in; its time
        is reported apart); a witness; the N renders; a witness again. The witness is the default prompt
        at seed 42; the machine drifts by a few percent over an hour, and the two witnesses bound that
        drift: a series whose witness moved by more than 13 % is not comparable to another. The Mac
        is kept awake for the series. Each render:
          wall_s       from the request to the PNG, on this command's clock (what we publish)
          engine_s     the app's own "seconds" for the image
          peak_GiB     the phys_footprint of the app and of its engine's process (silicore-worker) together,
                       read every 100 ms, the maximum (what we publish)
          start_GiB    the footprint just before the request: what the app and its engine held already
          swapouts     pages swapped out during the render (vm_stat's Swapouts); disk_read_GB the reads of both
          md5          of the decoded 8-bit RGB pixels: within a series with the Neural Engine off, the same model,
                       prompt, seed, size and settings must give the same md5 (a mismatch is a defect: report it); with
                       it on its share may move between renders, and the pixels with it; from one macOS to
                       the next the bits may change
        beside the model, variant, steps, seed, app version, chip, memory, macOS, power
        source and thermal state, and what the app said as the render was asked:
          neural_engine  whether the Neural Engine was allowed, on or off (help set)
          budget         its memory limit B, in GiB (help set)
        A render's prompt is encoded once and cached: with several renders on
        one prompt the encoder runs only the first time; give several --prompt to include it each time.

        Output: stdout, JSON lines — one {"type": "render", …} per render, then the verdict
        {"ok": true, "summary": {"median_seconds", "witness_head_seconds", "witness_tail_seconds",
        "witness_drift", "peak_gib", "swapouts", "bits_stable", "neural_engine", "budget_bytes", "notes", …},
        "tsv": "<path>"}. stderr: the same, for a person, the switch and B on its first line and in the summary. The TSV (default siliconed-measure-<date>-<--model, or default>-<size>.tsv in
        the current folder) has one line per render, the witnesses and the load included.
        --out keeps the PNGs there; otherwise they are deleted after they are hashed.
        --ref, repeatable: an edit measured, these pictures the references of every render, the witnesses included (help edit).
        --tag labels the series in the TSV. After --, options go to "add" as they are (--steps, --lora);
        not --wait, --out, --batch, --ref, --model, --preview, --no-preview.

        For a comparison to mean something: the adapter plugged in, no other job on the Mac, the app
        freshly opened for a memory figure (a peak read after other models ran includes what they left).

        FAILURES: usage (exit 2), app_not_running (exit 3), busy (a render or an installation is running), model (unknown
        or not installed), render (the render failed: its "error" and message), write. The rows measured before a failure stay in the TSV.
        """, fr: """
        silicontrol measure [--model ID] [--size 512|1024|WxH] [--renders N] [--seed S] [--prompt TEXTE]…
                            [--ref IMAGE]… [--tsv FICHIER] [--out DOSSIER] [--settle SECONDES] [--tag TEXTE] [-- options de add]

        Refait nos temps et nos pics chez vous, avec cette seule app : une série de rendus, chacun chronométré
        de la demande au PNG, le pic mémoire de l'app échantillonné pendant qu'elle rend, les pixels hachés.
        Défauts : z-image, 1024x1024, 3 rendus, graine 42, « a 30 year old woman posing in a library »,
        15 s de repos d'abord. --size se lit comme « add » lit un format (832x1216, 832 × 1216, 1024 un carré) ;
        si le modèle le rend, l'app le dit au premier rendu.

        La série : la file doit être libre (sinon « busy ») ; un rendu de chargement (les poids entrent ; son temps
        est donné à part) ; un témoin ; les N rendus ; un témoin encore. Le témoin est le prompt par défaut à la
        graine 42 ; la machine dérive de quelques pour cent en une heure, et les deux témoins bornent cette
        dérive : une série dont le témoin a bougé de plus de 13 % ne se compare pas à une autre. Le Mac reste
        éveillé pendant la série. Pour chaque rendu :
          wall_s       de la demande au PNG, sur l'horloge de cette commande (ce que nous publions)
          engine_s     les « seconds » de l'app pour l'image
          peak_GiB     le phys_footprint de l'app et du processus de son moteur (silicore-worker) ensemble,
                       lu toutes les 100 ms, le maximum (ce que nous publions)
          start_GiB    l'empreinte juste avant la demande : ce que l'app et son moteur tenaient déjà
          swapouts     pages écrites en swap pendant le rendu (Swapouts de vm_stat) ; disk_read_GB les lectures des deux
          md5          des pixels décodés en RGB 8 bits : dans une série le Neural Engine éteint, même modèle, prompt,
                       graine, format et réglages doivent donner le même md5 (un écart est un défaut : le signaler) ;
                       allumé, sa part peut bouger d'un rendu à l'autre, et les pixels avec elle ;
                       d'un macOS au suivant les bits peuvent changer
        avec le modèle, la version, les pas, la graine, la version de l'app, la puce, la mémoire,
        macOS, la source d'alimentation et l'état thermique, et ce que l'app disait quand le rendu a été demandé :
          neural_engine  si le Neural Engine était autorisé, on ou off (help set)
          budget         sa limite de mémoire B, en Gio (help set)
        Le prompt d'un rendu est encodé une fois puis gardé :
        avec plusieurs rendus du même prompt, l'encodeur ne tourne que la première fois ; plusieurs --prompt
        l'incluent à chaque fois.

        Sortie : stdout, des lignes JSON — une {"type": "render", …} par rendu, puis le verdict
        {"ok": true, "summary": {"median_seconds", "witness_head_seconds", "witness_tail_seconds",
        "witness_drift", "peak_gib", "swapouts", "bits_stable", "neural_engine", "budget_bytes", "notes", …},
        "tsv": "<chemin>"}. stderr : la même chose, pour une personne, l'interrupteur et B sur sa première ligne et dans le résumé. Le TSV (par défaut siliconed-measure-<date>-<--model, ou default>-<format>.tsv
        dans le dossier courant) a une ligne par rendu, témoins et chargement compris.
        --out garde les PNG là ; sinon ils sont effacés une fois hachés.
        --ref, répétable : une édition mesurée, ces images les références de chaque rendu, témoins compris (help edit).
        --tag nomme la série dans le TSV. Après --, les options vont à « add » telles quelles (--steps, --lora) ;
        pas --wait, --out, --batch, --ref, --model, --preview, --no-preview.

        Pour qu'une comparaison veuille dire quelque chose : le secteur branché, aucun autre travail sur le Mac,
        l'app fraîchement ouverte pour un chiffre de mémoire (un pic lu après d'autres modèles inclut ce qu'ils ont laissé).

        ÉCHECS : usage (sortie 2), app_not_running (sortie 3), busy (un rendu ou une installation tourne), model (inconnu
        ou pas installé), render (le rendu a échoué : son « error » et son message), write. Les lignes déjà mesurées restent dans le TSV.
        """),
    ]
}
