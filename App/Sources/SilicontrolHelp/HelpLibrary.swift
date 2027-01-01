// The help's pages of the models and the library: install, import, uninstall, the library's place, the compiled programs, the other Macs.

extension RemoteControlHelp {
    static let libraryPages: [String: Page] = [
        "models": Page(en: """
        silicontrol models

        The models the app shows, installed or not: Z-Image Turbo, Anima Turbo, Krea 2 Turbo,
        MOSS-Image, Qwen-Image-2.1 Turbo, Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B and MiniMax-H3-Image;
        beside MOSS-Image, its Base and Kromoss; for videos, MiniMax H3
        (« add » refuses a model the app does not show). Read it before « add »: the ids and the formats come from here.

        Answer:
          {"ok": true, "models": [
            {"id": "z-image", "name": "Z-Image Turbo", "ready": true, "default": true, "default_steps": 8,
             "formats": ["1024x1024", "832x1216", …], "commercial_license": true,
             "license": "Apache 2.0", "license_accepted": true,
             "license_urls": ["https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/<sha>/README.md"],
             "edit": false, "stack": "int8",
             "stacks": [{"stack": "float", "disk_bytes": 20357263360, "installed": false},
                          {"stack": "int8", "disk_bytes": 11749122176, "installed": true}],
             "loras": []},
            {"id": "krea2", "ready": false, "default": false, "edit": null,
             "stack": null, "missing": "<the absent file>", "install": "silicontrol install krea2", …}, …]}

        id          → --model of « add »; "default": true = the one taken without --model
        stacks      → the stacks a model installs in, each with its space on disk and whether
                      it is whole there ("installed"): "float" (the publisher's weights, bf16)
                      and "int8" (the default; 8-bit weights as published, by the publisher's
                      distributor or by third parties: smaller on disk, an image slightly
                      different). Both can be installed side by side; they share the small files
                      (tokenizer, VAE, and Anima's text encoder, which has no 8-bit publication)
        stack       → the stack the model renders with (install --float|--int8 switches
                      between two installed ones); null while the model is not installed, or
                      renders a mix of files
        components  → per component ("text_encoder", "dit", "vae"), the file "read" and the "files" there are, each
                      with its "format" and its "place": --text-encoder, --dit, --vae of « add » and « install »,
                      and « set » (absent while the model is not installed)
        loras.lora  → --lora of « add » (only the LoRAs of THIS model)
        loras.triggers → the words that call the LoRA, to put in the prompt; only when its file
                      states them (many state none: see their publisher's page)
        loras.note  → the user's own phrase on what it does, told to the assistant (help lora); only when written
        loras.steps → the steps a distilled LoRA is made for, when its file's name states them
                      ("…-8-steps…", "…_4step_…"): « add » takes them without --steps, and a
                      guidance of 1 (or its name's "cfg") without --guidance
        turbo       → the LoRA the app offers to render the model in fewer steps (absent for a model already
                      distilled): {"lora": "MOSS-Image-SFT-8-steps-dmd", "steps": 8, "disk_bytes": 1189176800,
                      "installed": false, "authors": "…", "license_urls": […]}; « install ID --turbo » offers it.
                      Once installed it is in "loras", and « add --lora » takes it
        edit        → the model accepts --ref (editing an image with a prompt); null while it is
                      not installed
        default_guidance → the guidance scale it renders at without --guidance (MOSS-Image: 3);
                      null when it does not guide, or is not installed
        start_image → "start_image": true when the model starts from an image (img2img: add --image,
                      start-image) — Z-Image, Anima, Krea 2, MOSS-Image, Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B; absent
                      while it is not installed
        last_image  → "last_image": true when the model ends on an image too (a video's last frame:
                      add --last-image, lab role N end) — MiniMax H3
        video_seconds → the lengths its videos come in (add --seconds), the first by default; absent
                      for a model of pictures
        workaround  → "workaround": true when the model offers a workaround (add --workaround, the
                      button beside Generate) — MiniMax-H3-Image
        formats     → the suggested formats; any valid WxH is accepted (help add)
        license_urls → the license file(s) on Hugging Face, at the revision the installation takes:
                      the model's, then each component under a license of its own (int8 files: the
                      publisher's, then each third party's model card). Z-Image has none: its model card, which
                      declares Apache 2.0.
        commercial_license → false: the model is for non-commercial use (Anima: CircleStone Labs
                      Non-Commercial — its images may still be used commercially, the license says
                      so). Krea 2 Community is true with
                      conditions: under $1M of annual revenue, a content filter wherever the model
                      is deployed
        license_accepted → false: the first render of this model waits until the user accepts its
                      license in the app (a sheet shows it); declined, the job ends in "error"
                      with "code": "license_not_accepted"
        not_read    → an imported model: what its file holds that no render reads, "text" (a text encoder), "vae",
                      or nothing; it renders with its family's own, and may differ from its author's images
        "enlargers", beside "models": what « Enlarge › Detailed » works with (help enlarge), each
          {"id", "name", "ready", "stack", "stacks", "license", "license_urls", "license_accepted",
                      "factors", "creativities"}
        "weights", beside "models": the text encoders and the VAEs imported (help import), each
          {"id": "krea2/text/my_encoder", "component": "text", "format": "int4", "disk_bytes": 2814694400, "models": ["krea2"], "vision_borrowed": []}
                      — format: int8, int4 (rendered as int8, its values unchanged), bf16, fp16,
                      fp32, fp8 (a text encoder's quantized to int8 as it is read, the file unchanged,
                      or bf16 beside layers in floats; a VAE's computed in bf16), or a GGUF's q8, q6,
                      q5 (computed in bf16), q4, q3, q2 (quantized again to int8 as they are read, the
                      file unchanged), or nvfp4 (computed in int8 or bf16); models: those that read it; id: what « uninstall » takes;
                      vision_borrowed: those of them that read pictures with the vision part of their installed
                      encoder, a text encoder's file having none: not its author's
        A model with "ready": false cannot render; its "install" field is the command that offers
        it in the app (help install) — the user reads the license and the size, and accepts there.
        """, fr: """
        silicontrol models

        Les modèles que l'app montre, installés ou non : Z-Image Turbo, Anima Turbo, Krea 2 Turbo,
        MOSS-Image, Qwen-Image-2.1 Turbo, Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B et MiniMax-H3-Image ;
        à côté de MOSS-Image, sa Base et Kromoss ; pour les vidéos, MiniMax H3
        (« add » refuse un modèle que l'app ne montre pas). À lire avant « add » : les ids et les formats viennent d'ici.

        Réponse :
          {"ok": true, "models": [
            {"id": "z-image", "name": "Z-Image Turbo", "ready": true, "default": true, "default_steps": 8,
             "formats": ["1024x1024", "832x1216", …], "commercial_license": true,
             "license": "Apache 2.0", "license_accepted": true,
             "license_urls": ["https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/<sha>/README.md"],
             "edit": false, "stack": "int8",
             "stacks": [{"stack": "float", "disk_bytes": 20357263360, "installed": false},
                          {"stack": "int8", "disk_bytes": 11749122176, "installed": true}],
             "loras": []},
            {"id": "krea2", "ready": false, "default": false, "edit": null,
             "stack": null, "missing": "<le fichier absent>", "install": "silicontrol install krea2", …}, …]}

        id          → --model de « add » ; "default": true = celui pris sans --model
        stacks      → les piles dans lesquelles s'installe un modèle, chacune avec sa place sur
                      le disque et si elle y est entière ("installed") : "float" (les poids de
                      l'éditeur, bf16) et "int8" (le défaut ; poids 8 bits tels que publiés, par
                      le distributeur de l'éditeur ou par des tiers : plus léger sur le disque, une
                      image légèrement différente). Les deux s'installent côte à côte ; elles
                      partagent les petits fichiers (tokenizer, VAE, et l'encodeur de texte d'Anima,
                      qui n'a pas de publication 8 bits)
        stack       → la pile avec laquelle le modèle rend (install --float|--int8 passe de
                      l'une à l'autre de deux piles installées) ; null pour un mélange, et tant que le modèle n'est
                      pas installé
        components  → par composant ("text_encoder", "dit", "vae"), le fichier lu ("read") et ceux qu'il y a ("files"),
                      chacun avec son "format" et sa "place" : --text-encoder, --dit, --vae de « add » et
                      « install », et « set » (absent tant que le modèle n'est pas installé)
        loras.lora  → --lora de « add » (seulement les LoRA de CE modèle)
        loras.triggers → les mots qui appellent le LoRA, à mettre dans le prompt ; seulement quand
                      son fichier les donne (beaucoup n'en donnent pas : voir la page de l'auteur)
        loras.note  → la phrase de l'utilisateur sur ce qu'elle fait, dite à l'assistant (help lora) ; seulement si elle est écrite
        loras.steps → les pas pour lesquels un LoRA distillé est fait, quand le nom de son fichier
                      les dit (« …-8-steps… », « …_4step_… ») : « add » les prend sans --steps, et un
                      guidage de 1 (ou le « cfg » de son nom) sans --guidance
        turbo       → la LoRA que l'app propose pour rendre le modèle en moins de pas (absent pour un modèle déjà
                      distillé) : {"lora": "MOSS-Image-SFT-8-steps-dmd", "steps": 8, "disk_bytes": 1189176800,
                      "installed": false, "authors": "…", "license_urls": […]} ; « install ID --turbo » la propose.
                      Installée, elle est dans "loras", et « add --lora » la prend
        edit        → le modèle accepte --ref (édition d'une image par un prompt) ; null tant
                      qu'il n'est pas installé
        default_guidance → l'échelle du guidage qu'il prend sans --guidance (MOSS-Image : 3) ;
                      null s'il ne guide pas, ou n'est pas installé
        start_image → "start_image": true quand le modèle part d'une image (img2img : add --image,
                      start-image) — Z-Image, Anima, Krea 2, MOSS-Image, Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B ; absent
                      tant qu'il n'est pas installé
        last_image  → "last_image": true quand le modèle finit aussi sur une image (la dernière image
                      d'une vidéo : add --last-image, lab role N end) — MiniMax H3
        video_seconds → les durées de ses vidéos (add --seconds), la première par défaut ; absent
                      pour un modèle d'images
        workaround  → "workaround": true quand le modèle propose un contournement (add --workaround,
                      le bouton à côté de Générer) — MiniMax-H3-Image
        formats     → les formats conseillés ; tout WxH valide est accepté (help add)
        license_urls → le(s) fichier(s) de licence sur Hugging Face, à la révision que l'installation
                      prend : celui du modèle, puis chaque composant sous une licence propre
                      (des fichiers int8 : celui de l'éditeur, puis la fiche de chaque tiers). Z-Image n'en a pas : sa
                      fiche, qui déclare Apache 2.0.
        commercial_license → false : le modèle est d'usage non commercial (Anima : CircleStone Labs
                      Non-Commercial — ses images restent utilisables commercialement, la licence
                      le dit). Krea 2 Community est true
                      sous conditions : moins d'un million de dollars de chiffre d'affaires annuel,
                      un filtre de contenu partout où le modèle est déployé
        license_accepted → false : le premier rendu de ce modèle attend que l'utilisateur accepte
                      sa licence dans l'app (une feuille la montre) ; refusée, le travail finit en
                      "error" avec "code": "license_not_accepted"
        not_read    → un modèle importé : ce que son fichier porte et qu'aucun rendu ne lit, "text" (un encodeur
                      de texte), "vae", ou rien ; il rend avec ceux de sa famille, et peut différer des images de son auteur
        "enlargers", à côté de "models" : ce avec quoi travaille « Agrandir › Détaillé » (help enlarge), chacun
          {"id", "name", "ready", "stack", "stacks", "license", "license_urls", "license_accepted",
                      "factors", "creativities"}
        "weights", à côté de "models" : les encodeurs de texte et les VAE importés (help import), chacun
          {"id": "krea2/text/mon_encodeur", "component": "text", "format": "int4", "disk_bytes": 2814694400, "models": ["krea2"], "vision_borrowed": []}
                      — format : int8, int4 (rendu comme de l'int8, ses valeurs inchangées), bf16,
                      fp16, fp32, fp8 (celui d'un encodeur de texte quantifié en int8 à la lecture, le fichier
                      inchangé, ou bf16 à côté de couches en flottants ; celui d'un VAE calculé en bf16),
                      ou d'un GGUF q8, q6, q5 (calculés en bf16), q4, q3, q2 (quantifiés de nouveau,
                      en int8, à la lecture, le fichier inchangé), ou nvfp4 (calculé en int8 ou bf16) ; models : ceux qui le lisent ; id : ce que prend « uninstall » ;
                      vision_borrowed : ceux d'entre eux qui lisent les images avec la partie vision de leur
                      encodeur installé, le fichier n'en ayant pas : ce n'est pas celle de son auteur
        Un modèle "ready": false ne peut pas rendre ; son champ "install" est la commande qui le
        propose dans l'app (help install) — l'utilisateur y lit la licence et la place, et accepte.
        """),

        "install": Page(en: """
        silicontrol install ID [--turbo] [--float|--int8] [--text-encoder FILE] [--dit FILE] [--vae FILE]
        silicontrol install writer [--float|--int8]
        silicontrol install kandinsky-sr [--float|--int8]
        silicontrol install stop

        Opens the app's Models sheet on the model ID (an "id" of « models »), with its license and
        what is left to download. NOTHING is downloaded by the command: the user reads, then
        clicks « Accept and Install » in the app (tens of GB, several minutes). The answer comes at
        once:
          {"ok": true, "model": "krea2", "installed": false, "stack": "int8", "message": "…"}
          {"ok": true, "model": "z-image", "installed": true, "stack": "float", "message": "already installed"}
        Then « silicontrol models » says "ready": true once the installation is done, and « status »
        follows it ("installing": the file, the bytes received and the total).

        A model may take a file no installation downloads: the user fetches it from its publisher,
        then imports it. While the library lacks it, the answer lists it under "awaited":
        [{"file": "…", "page": "https://…"}]; when nothing else is left, "message" says so and
        « import » is the next step.

        Without a flag, the files the model renders with are kept (none installed: the int8 stack,
        preselected — the user sees both): a command that names no stack never switches them.
        --float     the float stack (the publisher's weights);
        --int8      the int8 stack (the "stacks" of « models »).
                    Both stacks of a model can be installed side by side. Naming one that is whole
                    on disk beside the one rendered switches to it at once, with no download and no
                    sheet ("installed": true). Naming one that is not offers its installation; when
                    the disk can take it only in place of the other, the sheet says so and the user
                    accepts the removal there — the model cannot render until the new one is whole.

        --text-encoder, --dit, --vae
                    a file already in the library for that component (help set), read in place of the stack's: at once on
                    a model installed, once the installation is done on another.
        --turbo     the model's turbo LoRA (the "turbo" of « models »): with the model, its box ticked in the sheet, or
                    alone when the model is installed and no stack nor file is named. The user accepts there; it is then
                    put in the model's stack with its steps and its guidance. "installed": true when it is already there.

        install writer offers the writer's language model alone (Qwen3-VL-8B) without the image model its encoder comes
        with, the same way: its license, what is left to download, and the user accepts in the app. Installing that model
        afterwards downloads none of its files again, and removing one keeps what the other reads. "installed": true when it
        is already there (alone, or with its model) and no other stack is named. On a Mac followed, its
        writer, installed there.

        install kandinsky-sr offers the model « Enlarge › Detailed » works with (help enlarge), the same way;
        « models » says where it is, under "enlargers".

        On a Mac followed (Compute On), install asks that Mac: the user accepts the license in this window, and that Mac downloads.
        A version that replaces another waits for a click on its screen.

        install stop is « Stop » in the Models sheet: the installation in progress stops; what was downloaded is kept,
        the file in progress included, and the next installation resumes from it. It works on a Mac followed too (this Mac's
        own upload of a file to import there, deleted on both sides; else the lender's installation). Answer: {"ok": true, "stopped": true | false}.

        FAILURES: usage (also: two stack flags together, a stack or a turbo LoRA the model does not have), model
        (unknown), busy (a render or an installation is running: wait, then retry), link (the session with the
        other Mac is down).
        """, fr: """
        silicontrol install ID [--turbo] [--float|--int8] [--text-encoder FICHIER] [--dit FICHIER] [--vae FICHIER]
        silicontrol install writer [--float|--int8]
        silicontrol install kandinsky-sr [--float|--int8]
        silicontrol install stop

        Ouvre la feuille Modèles de l'app sur le modèle ID (un "id" de « models »), avec sa licence
        et ce qui reste à télécharger. La commande ne télécharge RIEN : l'utilisateur lit, puis
        clique « Accepter et installer » dans l'app (des dizaines de Go, plusieurs minutes). La
        réponse vient tout de suite :
          {"ok": true, "model": "krea2", "installed": false, "stack": "int8", "message": "…"}
          {"ok": true, "model": "z-image", "installed": true, "stack": "float", "message": "already installed"}
        Ensuite « silicontrol models » dit "ready": true quand l'installation est finie, et « status »
        la suit ("installing" : le fichier, les octets reçus et le total).

        Un modèle peut demander un fichier qu'aucune installation ne télécharge : l'utilisateur le
        prend chez son éditeur, puis l'importe. Tant que la bibliothèque ne l'a pas, la réponse le
        liste sous "awaited" : [{"file": "…", "page": "https://…"}] ; quand il ne reste rien
        d'autre, "message" le dit et « import » est la suite.

        Sans drapeau, les fichiers avec lesquels le modèle rend sont gardés (aucun installé : la
        pile int8, présélectionnée — l'utilisateur voit les deux) : une commande qui ne nomme pas de
        pile n'en change jamais.
        --float     la pile flottante (les poids de l'éditeur) ;
        --int8      la pile int8 (les "stacks" de « models »).
                    Les deux piles d'un modèle s'installent côte à côte. En nommer une qui est
                    entière sur le disque à côté de celle qui rend y passe aussitôt, sans
                    téléchargement ni feuille ("installed": true). En nommer une qui n'y est pas
                    propose son installation ; quand le disque ne peut la prendre qu'à la place de
                    l'autre, la feuille le dit et l'utilisateur y accepte le retrait — le modèle ne
                    peut plus rendre tant que la nouvelle n'est pas entière.

        --text-encoder, --dit, --vae
                    un fichier déjà dans la bibliothèque pour ce composant (help set), lu à la place de celui de la pile :
                    aussitôt pour un modèle installé, une fois l'installation finie pour un autre.
        --turbo     la LoRA turbo du modèle (le "turbo" de « models ») : avec le modèle, sa case cochée dans la feuille,
                    ou seule quand le modèle est installé et qu'aucune pile ni aucun fichier n'est nommé. L'utilisateur y
                    accepte ; elle se met alors dans la pile du modèle avec ses pas et son guidage. "installed": true
                    quand elle est déjà là.

        install writer propose le modèle de langue du rédacteur seul (Qwen3-VL-8B) sans le modèle d'image dont son encodeur
        vient, de la même façon : sa licence, ce qui reste à télécharger, et l'utilisateur accepte dans l'app. Installer ce
        modèle ensuite ne retélécharge aucun de ses fichiers, et supprimer l'un garde ce que l'autre lit. "installed": true
        quand il est déjà là (seul, ou avec son modèle) et qu'aucune autre pile n'est nommée. Sur un Mac suivi, c'est
        son rédacteur, installé là-bas.

        install kandinsky-sr propose le modèle de « Agrandir › Détaillé » (help enlarge), de la même façon ;
        « models » dit où il en est, sous "enlargers".

        Sur un Mac suivi (Calculer sur), install demande à ce Mac : l'utilisateur accepte la licence dans cette fenêtre, et ce
        Mac télécharge. Une version qui en remplace une autre attend un clic sur son écran.

        install stop est « Arrêter » dans la feuille Modèles : l'installation en cours s'arrête ; ce qui a été
        téléchargé est gardé, le fichier en cours compris, et la prochaine installation reprend de là. Il marche aussi sur un Mac suivi
        (l'envoi par ce Mac d'un fichier à y importer, supprimé des deux côtés ; sinon l'installation du prêteur). Réponse : {"ok": true, "stopped": true | false}.

        ÉCHECS : usage (aussi : deux drapeaux de pile ensemble, une pile ou une LoRA turbo que le modèle n'a pas), model
        (inconnu), busy (un rendu ou une installation tourne : attendre, puis réessayer), link (la session avec
        l'autre Mac est coupée).
        """),

        "import": Page(en: """
        silicontrol import FILE [FILE…]   (.safetensors, or .gguf for a model, a text encoder or a VAE)

        Brings files into the library, as the app's « Import a Model or LoRA… » does: each is
        recognized by its tensors (their names and shapes, not what its metadata say) as a LoRA, as
        the image model of one family, or as a text encoder or a VAE, then copied as it is. Nothing is converted, nothing is
        downloaded. Every file is recognized before any is copied: one refusal imports nothing.
        The answer comes at once, the copy goes on in the app:
          {"ok": true, "importing": [{"file": "inCase.safetensors", "kind": "lora", "model": "anima"},
                                     {"file": "myFineTune.safetensors", "kind": "model", "model": "z-image", "not_read": []},
                                     {"file": "myVAE.safetensors", "kind": "vae", "model": "anima"}]}
        "kind" is lora, model, text (a text encoder) or vae. A model's "not_read" says what else its file holds and no render reads, a text encoder's "vision_borrowed" the models that read pictures with their installed encoder's vision part (help models). Then « silicontrol models » lists them: a LoRA under its model's "loras" (« add --lora NAME »),
        an imported model as a model of its own, with its family's license, steps and formats; a text
        encoder or a VAE in "weights", with its format and every model that reads it. A file of a name
        already there in another format is kept beside it, its format added to its name.

        A path is relative to the directory the command is run from. On a Mac followed, the file is sent there and imported there.

        FAILURES: usage (no file, a file that is neither a .safetensors nor a .gguf), busy (a render or an
        installation is running: wait, then retry), link (the session with the other Mac is down),
        file_missing, import_refused (neither a LoRA nor a component of a supported family: the
        message says what is missing), import_needs_family (a model whose family is not installed: « install »
        it first), import_needs_tower (a text encoder whose vision part is in a second file, and no encoder installed
        to take one from: « install » the model named), import_base_model (a publisher's base model, not distilled: it would not render in
        8 steps), unsupported_lora (LoKr, LoHa, DoRA, a text encoder's LoRA…).
        """, fr: """
        silicontrol import FICHIER [FICHIER…]   (.safetensors, ou .gguf pour un modèle, un encodeur de texte ou un VAE)

        Fait entrer des fichiers dans la bibliothèque, comme « Importer un modèle ou une LoRA… » dans
        l'app : chacun est reconnu à ses tenseurs (leurs noms et leurs formes, pas ce que disent ses
        métadonnées) comme un LoRA, comme le modèle d'image d'une famille, ou comme un encodeur de
        texte ou un VAE, puis copié tel quel.
        Rien n'est converti, rien n'est téléchargé. Tous les fichiers sont reconnus avant qu'aucun
        soit copié : un seul refus n'importe rien. La réponse vient tout de suite, la copie se
        poursuit dans l'app :
          {"ok": true, "importing": [{"file": "inCase.safetensors", "kind": "lora", "model": "anima"},
                                     {"file": "myFineTune.safetensors", "kind": "model", "model": "z-image", "not_read": []},
                                     {"file": "monVAE.safetensors", "kind": "vae", "model": "anima"}]}
        "kind" vaut lora, model, text (un encodeur de texte) ou vae. Le "not_read" d'un modèle dit ce que son fichier
        porte en plus et qu'aucun rendu ne lit, le "vision_borrowed" d'un encodeur de texte les modèles qui lisent
        les images avec la partie vision de leur encodeur installé (help models).
        Ensuite « silicontrol models » les liste : un LoRA sous les "loras" de son modèle
        (« add --lora NOM »), un modèle importé comme un modèle à part entière, avec la licence, les
        pas et les formats de sa famille ; un encodeur de texte ou un VAE dans "weights", avec son
        format et tous les modèles qui le lisent. Un fichier dont le nom est déjà pris dans un autre
        format est gardé à côté, son format ajouté à son nom.

        Un chemin est relatif au dossier d'où la commande est lancée. Sur un Mac suivi, le fichier y est envoyé et importé.

        ÉCHECS : usage (aucun fichier, un fichier qui n'est ni un .safetensors ni un .gguf), busy (un rendu ou
        une installation tourne : attendre, puis réessayer), link (la session avec l'autre Mac
        est coupée), file_missing, import_refused (ni un LoRA ni un composant d'une famille connue : le message
        dit ce qui manque), import_needs_family (un modèle dont la famille n'est pas installée :
        « install » d'abord), import_needs_tower (un encodeur de texte dont la partie vision est dans un second
        fichier, sans encodeur installé où la prendre : « install » du modèle nommé), import_base_model (un modèle de base d'éditeur, non distillé : il ne
        rendrait pas en 8 pas), unsupported_lora (LoKr, LoHa, DoRA, LoRA d'encodeur de texte…).
        """),

        "compiled": Page(en: """
        silicontrol compiled
        silicontrol compiled erase

        Settings › Macs › This Mac's « Compiled for This Mac »: what Core AI compiled of the engine's functions for this
        Mac, kept so that the next render starts at once. Alone, it is weighed. erase erases it, as « Erase… » does: the
        engine does it between two pieces of work — after the render under way, before the ones asked after — and the
        answer comes once it is done. Each model's next render compiles again what it needs, from a few seconds to a
        minute. An update of the app erases it by itself, at launch.

        Answer: {"ok": true, "compiled_bytes": 1288490188, "erasing": false}
                {"ok": true, "freed_bytes": 1288490188, "compiled_bytes": 0}
        FAILURES: usage (another argument), busy (an erasure already under way), engine_stopped (the engine's process
        ended before it was done).
        """, fr: """
        silicontrol compiled
        silicontrol compiled erase

        « Compilé pour ce Mac », de Réglages › Mac › Ce Mac : ce que Core AI a compilé des fonctions du moteur pour ce
        Mac, gardé pour que le rendu suivant parte aussitôt. Seul, il est pesé. erase l'efface, comme « Effacer… » : le
        moteur le fait entre deux travaux — après le rendu en cours, avant ceux demandés ensuite — et la réponse vient
        une fois fini. Le rendu suivant de chaque modèle recompile ce qu'il lui faut, de quelques secondes à une minute.
        Une mise à jour de l'app l'efface d'elle-même, au lancement.

        Réponse : {"ok": true, "compiled_bytes": 1288490188, "erasing": false}
                  {"ok": true, "freed_bytes": 1288490188, "compiled_bytes": 0}
        ÉCHECS : usage (un autre argument), busy (un effacement déjà en cours), engine_stopped (le processus du moteur
        s'est arrêté avant la fin).
        """),

        "lora": Page(en: """
        silicontrol lora note "<name>" "<phrase>"

        What a LoRA does, in your own words, told to the assistant beside its name: an obscure name says nothing to it.
        <name> is a "loras.lora" of « models » (or its "name"). The phrase is one line of 120 characters at most; "" erases it.
        The same line is under each LoRA in the Models sheet, while the assistant is offered. It goes with the LoRA when it is removed.
        When many LoRAs leave the assistant no room, phrases are left out before names.
          {"ok": true, "lora": "zimage-flat-color-v2-1", "name": "zimage flat color v2 1", "note": "flat colours, no shading"}
        This Mac's library, as its writer is: allowed in another Mac's window.
        FAILURES: usage (a phrase too long too), lora (no such LoRA).
        """, fr: """
        silicontrol lora note "<nom>" "<phrase>"

        Ce que fait une LoRA, avec vos mots, dit à l'assistant à côté de son nom : un nom obscur ne lui dit rien.
        <nom> est un "loras.lora" de « models » (ou son "name"). La phrase tient en une ligne de 120 caractères au plus ; "" l'efface.
        La même ligne est sous chaque LoRA dans la fenêtre Modèles, tant que l'assistant est offert. Elle part avec la LoRA quand on la retire.
        Quand beaucoup de LoRA ne laissent pas de place à l'assistant, les phrases sont omises avant les noms.
          {"ok": true, "lora": "zimage-flat-color-v2-1", "name": "zimage flat color v2 1", "note": "aplats de couleur, sans ombres"}
        La bibliothèque de ce Mac, comme son rédacteur : permis dans la fenêtre d'un autre Mac.
        ÉCHECS : usage (aussi une phrase trop longue), lora (pas de telle LoRA).
        """),

        "uninstall": Page(en: """
        silicontrol uninstall ID [--stack float|int8] [--yes]
        silicontrol uninstall downloads|legacy [--yes]

        The Models sheet's removals. ID is a model of « models »: alone, « Uninstall… » — every file of the model goes, both stacks;
        with --stack, « Remove the … Version… » — the files that stack alone names go, what the other one names stays, and the
        model renders with the other one (refused when that stack is not installed, or is the only one: uninstall the model).
        An imported model's ID (« z-image/my-model ») is its « Remove »: its file alone goes, its family stays ("kind": "imported";
        no --stack). So does the "id" of one of the "weights" of « models », a text encoder or a VAE imported ("kind": "weights"). downloads is « Discard » on the interrupted downloads. legacy is « Free… » on the files no longer read: what
        version 0.21 converted and its old cache, and a file a model no longer publishes ("kind": "legacy", with "files"). Reinstalling downloads again.
        **Without --yes nothing is removed**: the answer says what would go and the room it frees.
          {"ok": true, "dry_run": true, "target": "z-image", "kind": "family", "frees_bytes": 11749122176,
           "message": "nothing was removed: add --yes to remove it"}
          {"ok": true, "dry_run": true, "target": "z-image", "kind": "stack", "stack": "float", "frees_bytes": 20350000000, …}
        With --yes: the same answer with "removed": true instead of "dry_run".
        A model's folder that is a link loses the link, never the files behind it, and they free nothing: "staying" lists where they
        are. The link itself stays while another model reads a file behind it. "stranded" lists the imported models that read the
        files going and will no longer render.
        Refused as the sheet greys it out: a render running or waiting, or an installation under way (busy); the library's
        disk absent (library_absent). On a Mac followed, --yes asks that Mac, and the removal waits for a click on its
        screen: "removed": false, "asked_of": its name. It belongs to whoever sits at the Mac whose models they are; legacy is refused there (remote).
        FAILURES: usage, model (unknown, or nothing of it installed, or no interrupted download, or no file left that is no longer read),
        busy, library_absent, link, remote.
        """, fr: """
        silicontrol uninstall ID [--stack float|int8] [--yes]
        silicontrol uninstall downloads|legacy [--yes]

        Les retraits de la feuille Modèles. ID est un modèle de « models » : seul, « Désinstaller… » — tous les fichiers du modèle partent,
        les deux piles ; avec --stack, « Retirer la version … » — les fichiers que seule cette pile nomme partent, ce que l'autre nomme
        reste, et le modèle rend avec l'autre (refusé quand cette pile n'est pas installée, ou qu'elle est la seule : désinstaller le
        modèle). L'ID d'un modèle importé (« z-image/mon-modele ») est son « Retirer » : son fichier seul part, sa famille reste
        ("kind": "imported" ; pas de --stack). De même l'"id" d'un des "weights" de « models », un encodeur de texte ou un VAE importé
        ("kind": "weights"). downloads est « Jeter » sur les téléchargements interrompus. legacy est « Libérer… »
        sur les fichiers qui ne servent plus : ce que la version 0.21 a converti et son ancien cache, et un fichier qu'un modèle ne
        publie plus ("kind": "legacy", avec "files"). Réinstaller télécharge de nouveau.
        **Sans --yes rien n'est retiré** : la réponse dit ce qui partirait et la place libérée.
          {"ok": true, "dry_run": true, "target": "z-image", "kind": "family", "frees_bytes": 11749122176,
           "message": "nothing was removed: add --yes to remove it"}
          {"ok": true, "dry_run": true, "target": "z-image", "kind": "stack", "stack": "float", "frees_bytes": 20350000000, …}
        Avec --yes : la même réponse avec "removed": true au lieu de "dry_run".
        Un dossier de modèle qui est un lien perd le lien, jamais les fichiers derrière, qui ne libèrent rien : "staying" dit où ils
        sont. Le lien reste tant qu'un autre modèle lit un fichier derrière lui. "stranded" dit les modèles importés qui lisent les
        fichiers retirés et ne rendront plus.
        Refusé comme la feuille le grise : un rendu en cours ou en attente, ou une installation en route (busy) ; le disque de la
        bibliothèque absent (library_absent). Sur un Mac suivi, --yes demande à ce Mac, et le retrait attend un clic sur son
        écran : "removed": false, "asked_of" : son nom. Il revient à qui est assis devant le Mac dont ce sont les modèles ; legacy y est refusé (remote).
        ÉCHECS : usage, model (inconnu, ou rien d'installé, ou aucun téléchargement interrompu, ou plus aucun fichier qui ne sert plus),
        busy, library_absent, remote.
        """),

        "macs": Page(en: """
        silicontrol macs
        silicontrol macs connect NAME | disconnect NAME
        silicontrol compute NAME|this

        Render › Compute On, from the terminal. macs lists the Macs paired to compute on, as the menu does, and their state; NAME is a Mac's
        name (case and accents aside) or its "id". compute NAME makes the window compute on that Mac — its queue and its history are shown,
        and every command follows (help contract) — and compute this brings it back to this Mac. A queue running here goes on. The switch
        is made as the menu makes it; the command answers once the session is up, or lost, or after 15 s ("link" says where it stands).
        macs connect and disconnect are Settings › Macs › Other Macs' buttons: the session kept, or dropped.
        Never a pairing, a loan or a forgetting: those are accepted by the person in front of the screens, in the window.

        Answer (macs): {"ok": true, "computing_on": null | "Mac mini", "pairings_read": true,
                        "macs": [{"name": "Mac mini", "id": "…", "state": "connected", "computing": false, "machine": "M4, 16 GB…"}],
                        "lending": false, "lent_to": [{"name": "MacBook", "connected": false}]}
          state: connected, connecting, lost (trying again), on_the_network, not_on_the_network, refused_forgotten (that Mac forgot this
          one: pair again, in the window), refused_version (the two must run the same version of Siliconed), refused_too_large
          (what that Mac sends is too large for one message).
          "pairings_read" false: the app has not read the Keychain yet (it does at launch if a Mac was paired, never without the user): the
          list is empty until Settings › Macs › Other Macs has been opened.
        Answer (macs connect|disconnect): {"ok": true, "mac": {"name": "Mac mini", "id": "…", "state": "connecting", …}}
        Answer (compute): {"ok": true, "computing_on": "Mac mini", "changed": true, "link": "connected", "message": "…" (if not yet)}
        FAILURES: usage, unknown_mac (no such paired Mac, or two of that name: use the "id"), link (that Mac refused the session).
        """, fr: """
        silicontrol macs
        silicontrol macs connect NOM | disconnect NOM
        silicontrol compute NOM|this

        Rendu › Calculer sur, depuis le terminal. macs liste les Mac appairés pour calculer, comme le menu, et leur état ; NOM est le nom d'un
        Mac (casse et accents mis à part) ou son "id". compute NOM fait calculer la fenêtre sur ce Mac — sa file et son historique sont
        montrés, et toutes les commandes suivent (help contract) — et compute this la ramène sur ce Mac. Une file qui tourne ici continue.
        Le basculement est fait comme le menu le fait ; la commande répond quand la session est établie, ou perdue, ou après 15 s ("link" dit
        où elle en est). macs connect et disconnect sont les boutons de Réglages › Mac › Autres Mac : la session gardée, ou lâchée.
        Jamais un appairage, un prêt ni un oubli : ceux-là sont acceptés par la personne devant les écrans, dans la fenêtre.

        Réponse (macs) : {"ok": true, "computing_on": null | "Mac mini", "pairings_read": true,
                          "macs": [{"name": "Mac mini", "id": "…", "state": "connected", "computing": false, "machine": "M4, 16 GB…"}],
                          "lending": false, "lent_to": [{"name": "MacBook", "connected": false}]}
          state : connected, connecting, lost (nouvel essai), on_the_network, not_on_the_network, refused_forgotten (ce Mac a oublié celui-ci :
          appairer de nouveau, dans la fenêtre), refused_version (les deux doivent faire tourner la même version de Siliconed), refused_too_large
          (ce que ce Mac envoie est trop gros pour un seul message).
          "pairings_read" false : l'app n'a pas encore lu le Trousseau (elle le fait au lancement si un Mac a été appairé, jamais sans
          l'utilisateur) : la liste est vide tant que Réglages › Mac › Autres Mac n'a pas été ouvert.
        Réponse (macs connect|disconnect) : {"ok": true, "mac": {"name": "Mac mini", "id": "…", "state": "connecting", …}}
        Réponse (compute) : {"ok": true, "computing_on": "Mac mini", "changed": true, "link": "connected", "message": "…" (si pas encore)}
        ÉCHECS : usage, unknown_mac (aucun Mac appairé de ce nom, ou deux : prendre l'"id"), link (ce Mac a refusé la session).
        """),

        "library": Page(en: """
        silicontrol library
        silicontrol library move DIR [--yes]
        silicontrol library home [--yes]
        silicontrol library open DIR
        silicontrol library local

        Settings › General's library buttons. Alone: where the library is, its size and the room left.
        move is « Move Library… »: DIR is a folder on another disk (a « Siliconed » folder is made in it, unless DIR is one or already holds
        a library you are moving). The files are copied and read back one by one, the old place is emptied last; the licenses you accepted
        and this Mac's settings stay on this Mac. home is « Move Back to This Mac ».
        **Without --yes nothing is copied**: the answer says what would be and the room there is.
          {"ok": true, "dry_run": true, "destination": "/Volumes/X/Siliconed", "files": 14, "bytes": 11749122176, "free_bytes": 400000000000,
           "message": "nothing was moved: add --yes to move it"}
        With --yes: {"type": "started", …}, then {"type": "progress", "percent": 37} lines, then the verdict with "library".
        A move stopped in the app leaves the library where it was ("stopped").
        open is « Open Library… » (a folder that already holds a library: nothing is moved), local « Use This Mac’s Library » (nothing is moved).
        All of them are this Mac's library, whatever Mac the window follows.
        Refused as Settings greys them out: a render or an installation under way (busy), the disk absent (library_absent), and for
        move and home a Mac followed (remote).
        Answer: {"ok": true, "library": {"path": "…", "elsewhere": true, "reachable": true, "volume": "X", "free_bytes": …, "used_bytes": …,
                 "this_mac": "…"}}
        FAILURES: usage, busy, library_absent, remote, library (already on this Mac; or the engine refused the destination — the library
          itself, a disk that is full, one that cannot be written to, another library's models: "message" says which), stopped.
        """, fr: """
        silicontrol library
        silicontrol library move DOSSIER [--yes]
        silicontrol library home [--yes]
        silicontrol library open DOSSIER
        silicontrol library local

        Les boutons de bibliothèque de Réglages › Général. Seul : où est la bibliothèque, sa taille et la place qui reste.
        move est « Déplacer la bibliothèque… » : DOSSIER est un dossier d'un autre disque (un dossier « Siliconed » y est créé, sauf si DOSSIER
        l'est déjà ou contient une bibliothèque qu'on déplace). Les fichiers sont copiés et relus un à un, l'ancien lieu est vidé en dernier ;
        les licences acceptées et les réglages de ce Mac restent sur ce Mac. home est « Ramener sur ce Mac ».
        **Sans --yes rien n'est copié** : la réponse dit ce qui le serait et la place qu'il y a.
          {"ok": true, "dry_run": true, "destination": "/Volumes/X/Siliconed", "files": 14, "bytes": 11749122176, "free_bytes": 400000000000,
           "message": "nothing was moved: add --yes to move it"}
        Avec --yes : {"type": "started", …}, puis des lignes {"type": "progress", "percent": 37}, puis le verdict avec "library".
        Un déplacement arrêté dans l'app laisse la bibliothèque où elle était ("stopped").
        open est « Ouvrir une bibliothèque… » (un dossier qui contient déjà une bibliothèque : rien n'est déplacé), local « Utiliser la
        bibliothèque de ce Mac » (rien n'est déplacé).
        Il s'agit toujours de la bibliothèque de ce Mac-ci, quel que soit le Mac que la fenêtre suit.
        Refusés comme Réglages les grise : un rendu ou une installation en route (busy), le disque absent (library_absent), et pour
        move et home un Mac suivi (remote).
        Réponse : {"ok": true, "library": {"path": "…", "elsewhere": true, "reachable": true, "volume": "X", "free_bytes": …, "used_bytes": …,
                   "this_mac": "…"}}
        ÉCHECS : usage, busy, library_absent, remote, library (déjà sur ce Mac ; ou le moteur a refusé la destination — la bibliothèque
          elle-même, un disque plein, un dossier où l'on ne peut pas écrire, les modèles d'une autre bibliothèque : "message" dit laquelle), stopped.
        """),
    ]
}
