// The help's pages of the writer: its two gestures from the terminal.

extension RemoteControlHelp {
    static let writerPages: [String: Page] = [
        "ask": Page(en: """
        silicontrol ask "<what you want>" [--image IMAGE]

        The assistant: what you want, in any language and in a few words, becomes the settings that make it. The writer (help
        rewrite) chooses among the installed models, their LoRAs, a shape and a number of images, in one step or several (an image,
        then a video of it), and each step's prompt is written as its model reads it. The first step is set in the line, ready for
        « Generate »; nothing renders. Nothing is written to disk.

          silicontrol ask "an ancient battle with krea, then make a video of it"
          silicontrol ask "make her jacket red" --image photo.jpg

        --image    a picture the request is about: a file, or an image of the history (i7).

        LINES: those of « rewrite », "gesture": "ask", then one {"type": "step", …} once each step's prompt is written.
        VERDICT:
          {"ok": true, "say": "A battle with Krea 2, then…", "start": true, "steps": [{"model": "krea2", "prompt": "…",
           "command": ["add", "--model", "krea2", "…", "1152x896"]}, …], "lab": {…}}
        command    the step as « silicontrol » renders it, a word an item. "step 1" among them stands for the image the first
                   step gave: put its name (i7) in its place.
        start      whether the request wants it made now; false for one that only asks to prepare it. Nothing renders either way.
        steps      empty when there is nothing to make here (no model for it, a picture missing): "say" tells why, and the line is
                   left as it was.
        FAILURES: those of « rewrite »; plan (the writer's answer cannot be followed: say it otherwise); ref, unknown_image.
        """, fr: """
        silicontrol ask "<ce que vous voulez>" [--image IMAGE]

        L'assistant : ce que vous voulez, dans votre langue et en quelques mots, devient les réglages qui le font. Le rédacteur
        (help rewrite) choisit parmi les modèles installés, leurs LoRA, une forme et un nombre d'images, en une étape ou plusieurs
        (une image, puis une vidéo d'elle), et le prompt de chaque étape s'écrit comme son modèle le lit. La première étape est
        posée dans la ligne, prête pour « Générer » ; rien ne se rend. Rien n'est écrit sur disque.

          silicontrol ask "une bataille antique avec krea, puis fais-en une vidéo"
          silicontrol ask "mets sa veste en rouge" --image photo.jpg

        --image    une image dont parle la demande : un fichier, ou une image de l'historique (i7).

        LIGNES : celles de « rewrite », "gesture": "ask", puis un {"type": "step", …} dès que le prompt d'une étape est écrit.
        VERDICT :
          {"ok": true, "say": "Une bataille avec Krea 2, puis…", "start": true, "steps": [{"model": "krea2", "prompt": "…",
           "command": ["add", "--model", "krea2", "…", "1152x896"]}, …], "lab": {…}}
        command    l'étape comme « silicontrol » la rend, un mot par élément. "step 1" y tient la place de l'image qu'a donnée la
                   première étape : mettre son nom (i7) à la place.
        start      la demande veut-elle que ce soit fait maintenant ; false quand elle demande seulement de préparer. Rien ne se rend
                   dans les deux cas.
        steps      vide quand il n'y a rien à faire ici (aucun modèle pour cela, une image qui manque) : "say" dit pourquoi, et la
                   ligne reste comme elle était.
        ÉCHECS : ceux de « rewrite » ; plan (la réponse du rédacteur ne peut pas être suivie : dites-le autrement) ; ref,
        unknown_image.
        """),
        "instructions": Page(en: """
        silicontrol instructions [--for ID]
        silicontrol instructions rewrite|describe|edit [--for ID] [--set "<text>" | --file PATH | --restore]
        silicontrol instructions assistant [--set "<text>" | --file PATH | --restore]
        silicontrol instructions assistant request|screen|plan|prompt [--set "<text>" | --file PATH | --restore]

        Settings › Writer, from the terminal: the instruction the writer is sent before each Rewrite, each Describe and, for a model
        whose edits it writes out (MiniMax-H3-Image), each edit — Siliconed's, or yours in its place. The whole text, as it is
        sent. What you leave untouched follows Siliconed's from version to version; a text equal to Siliconed's is not kept as yours.
        A short prompt written out inside a render follows it too.

          silicontrol instructions                                  every one: whose it is
          silicontrol instructions rewrite --for krea2              one: its text
          silicontrol instructions rewrite --for krea2 --file mine.txt
          silicontrol instructions describe --for anima --set "Write danbooru tags only."
          silicontrol instructions rewrite --for krea2 --restore    Siliconed's back
          silicontrol instructions assistant --set "For photos, always take Krea 2."

        --for ID    a model's id or a family, installed or not. Without it, the window's model, else the first installed.
        --set TEXT  yours, one argument in quotes; --file PATH reads it from a UTF-8 file. A blank one is refused.
        --restore   Siliconed's, as « Restore » in Settings; the assistant's preferences: none.
        assistant   your preferences, told to the assistant for each new image or video, 500 characters at most; a request that says
                    otherwise wins.
        assistant PASS  one of its own four instructions: request (every request, sorted), screen (the image on the screen, to change),
                    plan (something new), prompt (a prompt, changed). A mark such as {MODELS} stands for what the app writes
                    there as it sends the text; any other goes as written. No text is refused: the writer's room alone bounds it,
                    and a request that does not fit says so. A request instruction that asks for "do" and "skill" pilots the app;
                    without them it is a conversation: sent as it is, the answer shown in the assistant (⌘K), nothing run nor
                    rendered, each turn on its own. {SAFETY} is the app's where a request becomes an image (screen, plan), and said
                    again there after a text of yours. A text of yours whose answers the app cannot read says so: --restore.

        Answer, one instruction: {"ok": true, "for": "krea2", "kind": "rewrite", "edited": true, "text": "…"}, "text" what is sent.
        The list: {"ok": true, "instructions": [{"for": "z-image", "kind": "rewrite", "edited": false}, …]}.
        The assistant: {"ok": true, "kind": "assistant", "text": "…", "instruction": "…"}, "instruction" everything it is told:
        its four instructions, filled in, each under a line that says when it is sent.
        One of them: {"ok": true, "for": "assistant", "kind": "plan", "edited": false, "text": "…"}, its marks in it.
        Allowed while the window computes on another Mac: they are this Mac's, and what that Mac's writer is sent.
        FAILURES: usage (a change names what it changes; a blank text; preferences too long), model (--for names no model, or one with
        no instruction for an edit), model_absent (no model installed: name one with --for), unreadable (--file).
        """, fr: """
        silicontrol instructions [--for ID]
        silicontrol instructions rewrite|describe|edit [--for ID] [--set "<texte>" | --file CHEMIN | --restore]
        silicontrol instructions assistant [--set "<texte>" | --file CHEMIN | --restore]
        silicontrol instructions assistant request|screen|plan|prompt [--set "<texte>" | --file CHEMIN | --restore]

        Réglages › Rédacteur, depuis le terminal : la consigne envoyée au rédacteur avant chaque Réécrire, chaque Décrire et, pour un
        modèle dont il écrit les éditions (MiniMax-H3-Image), chaque édition — celle de Siliconed, ou la vôtre à sa place. Le texte
        entier, tel qu'il part. Ce que vous ne touchez pas suit celle de Siliconed d'une version à l'autre ; un texte égal à celui de
        Siliconed n'est pas gardé comme le vôtre. Un prompt court développé pendant un rendu la suit aussi.

          silicontrol instructions                                  toutes : à qui est chacune
          silicontrol instructions rewrite --for krea2              une : son texte
          silicontrol instructions rewrite --for krea2 --file la-mienne.txt
          silicontrol instructions describe --for anima --set "Write danbooru tags only."
          silicontrol instructions rewrite --for krea2 --restore    celle de Siliconed revient
          silicontrol instructions assistant --set "Pour les photos, prends toujours Krea 2."

        --for ID      l'id d'un modèle ou une famille, installé ou non. Sans lui, le modèle de la fenêtre, sinon le premier installé.
        --set TEXTE   la vôtre, un seul argument entre guillemets ; --file CHEMIN la lit dans un fichier UTF-8. Vide, elle est refusée.
        --restore     celle de Siliconed, comme « Rétablir » dans les Réglages ; pour les préférences de l'assistant : aucune.
        assistant     vos préférences, dites à l'assistant pour chaque nouvelle image ou vidéo, 500 caractères au plus ; une demande qui dit autre
                      chose l'emporte.
        assistant PASSE  une de ses quatre consignes : request (toute demande, triée), screen (l'image affichée, à changer), plan
                      (quelque chose de nouveau), prompt (un prompt changé). Un repère comme {MODELS} tient la place de ce que l'app
                      écrit en envoyant le texte ; tout autre part tel quel. Aucun texte n'est refusé : seule la place du rédacteur
                      le borne, et une demande qui n'y tient pas le dit. Une consigne request qui demande "do" et "skill" pilote
                      l'app ; sans eux, c'est une conversation : envoyée telle quelle, la réponse affichée dans l'assistant (⌘K),
                      rien n'est lancé ni rendu, chaque tour seul. {SAFETY} est à l'app là où une demande devient une image
                      (screen, plan), et y est redit après un texte à vous. Un texte à vous dont l'app ne peut pas lire les
                      réponses le dit : --restore.

        Réponse, une consigne : {"ok": true, "for": "krea2", "kind": "rewrite", "edited": true, "text": "…"}, "text" étant ce qui part.
        La liste : {"ok": true, "instructions": [{"for": "z-image", "kind": "rewrite", "edited": false}, …]}.
        L'assistant : {"ok": true, "kind": "assistant", "text": "…", "instruction": "…"}, "instruction" étant tout ce qu'on lui dit :
        ses quatre consignes, remplies, chacune sous une ligne qui dit quand elle part.
        L'une d'elles : {"ok": true, "for": "assistant", "kind": "plan", "edited": false, "text": "…"}, ses repères dedans.
        Permis quand la fenêtre calcule sur un autre Mac : elles sont à ce Mac, et c'est elles que son rédacteur reçoit.
        ÉCHECS : usage (un changement nomme ce qu'il change ; un texte vide ; des préférences trop longues), model (--for ne nomme aucun modèle,
        ou un modèle sans consigne d'édition), model_absent (aucun modèle installé : en nommer un avec --for), unreadable (--file).
        """),
        "rewrite": Page(en: """
        silicontrol rewrite "<text>" [--for ID]

        A language model rewrites a prompt the way the model it is aimed at reads best, under Siliconed's instruction for
        that model, or yours (help instructions). That writer is Qwen-Image-2.1's text encoder (Qwen3-VL-8B), which writes as installed: it is there once
        that model is (silicontrol install qwen-image-2.1), or installed alone (silicontrol install writer). Nothing is
        written to disk — the text comes back on the socket only (incognito). The text is one argument, in quotes, like
        « add »'s prompt. The same request writes the same text.

          silicontrol rewrite "woman posing in a library"
          silicontrol rewrite --for anima "1girl, library, solo"

        --for ID   the model to write for: an "id" of « models » (or its family) among the models installed. Without it,
                   the window's model, else the first installed.
        edits      where the model aimed at writes an edit out (MiniMax-H3-Image) and the line holds images to edit, the text
                   is the edit's instruction: the writer sees the images, in order, and writes what is kept and what changes.
        start      where the line's model starts from the line's starting image, the writer sees it and describes what it
                   shows; the text says what becomes of it. Not with --for another model.

        LINES — the first text takes a few seconds, the weights being read; they go back when it ends:
          {"type": "started", "gesture": "rewrite", "for": "qwen-image-2.1"}
          {"type": "waiting_for_machine"}             another program renders on this Mac: the writer begins once it is done
          {"type": "loading", "fraction": 0}          the weights start being read; then "fraction": 1, at the first token
          {"type": "text", "text": "A woman…"}        EVERYTHING written so far — cumulative, not a delta
        VERDICT:
          {"ok": true, "gesture": "rewrite", "for": "qwen-image-2.1", "text": "…", "tokens": 112}

        In the line itself, « Rewrite » beside the prompt: silicontrol lab rewrite (help lab).
        One gesture at a time, the window's included. An image that renders or waits has priority: the gesture is refused meanwhile ("busy"), and a
        render asked during a gesture waits for its end. A client that hangs up cancels it: the writing stops, the weights go
        back. The engine plans the memory itself when the gesture runs: nothing is checked before. While the window
        computes on another Mac, that Mac's writer writes, under the instructions of this one.
        FAILURES: usage, model (--for names none of the models installed), model_absent (the writer is installed alone, and
        no image model to write for), busy (an image renders or waits), writer_absent (no installed model carries a writer:
        install writer), writer_busy (another rewrite or describe is under way), link (the session with the other Mac is down),
        cancelled, prompt_too_long, writer_failed (it failed or wrote nothing; "message" says why), and the engine's codes
        (insufficient_memory: no plan fits this Mac's memory;
        engine_stopped: the engine's process went past this Mac's budget, or crashed — the next gesture starts another).
        """, fr: """
        silicontrol rewrite "<texte>" [--for ID]

        Un modèle de langage réécrit un prompt comme le modèle visé le lit le mieux, sous la consigne de Siliconed pour ce
        modèle, ou la vôtre (help instructions). Ce rédacteur est l'encodeur de texte de Qwen-Image-2.1 (Qwen3-VL-8B), qui écrit tel qu'installé : il est là
        dès que ce modèle l'est (silicontrol install qwen-image-2.1), ou installé seul (silicontrol install writer). Rien
        n'est écrit sur disque — le texte ne revient que par la socket (incognito). Le texte est un seul argument, entre
        guillemets, comme le prompt de « add ». La même demande écrit le même texte.

          silicontrol rewrite "woman posing in a library"
          silicontrol rewrite --for anima "1girl, library, solo"

        --for ID   le modèle pour lequel écrire : un "id" de « models » (ou sa famille) parmi les modèles installés. Sans lui,
                   le modèle de la fenêtre, sinon le premier installé.
        éditions   là où le modèle visé écrit une édition (MiniMax-H3-Image) et que la ligne tient des images à éditer, le texte
                   est la consigne de l'édition : le rédacteur voit les images, dans l'ordre, et écrit ce qui reste et ce qui change.
        départ     là où le modèle de la ligne part de l'image de départ qu'elle tient, le rédacteur la voit et décrit ce qu'elle
                   montre ; le texte dit ce qu'elle devient. Pas avec --for pour un autre modèle.

        LIGNES — le premier texte prend quelques secondes, les poids se lisent ; ils repartent à la fin :
          {"type": "started", "gesture": "rewrite", "for": "qwen-image-2.1"}
          {"type": "waiting_for_machine"}             un autre programme rend sur ce Mac : le rédacteur commence dès qu'il a fini
          {"type": "loading", "fraction": 0}          la lecture des poids commence ; puis "fraction": 1, au premier jeton
          {"type": "text", "text": "A woman…"}        TOUT ce qui est écrit jusque-là — cumulatif, pas un delta
        VERDICT :
          {"ok": true, "gesture": "rewrite", "for": "qwen-image-2.1", "text": "…", "tokens": 112}

        Dans la ligne même, « Réécrire » à côté du prompt : silicontrol lab rewrite (help lab).
        Un geste à la fois, celui de la fenêtre compris. Une image qui se rend ou attend est prioritaire : le geste est refusé pendant ce temps ("busy"),
        et un rendu demandé pendant un geste attend sa fin. Un client qui raccroche l'annule : l'écriture s'arrête, les poids
        repartent. Le moteur planifie lui-même la mémoire quand le geste tourne : rien n'est vérifié avant. Quand la
        fenêtre calcule sur un autre Mac, c'est son rédacteur qui écrit, sous les consignes de celui-ci.
        ÉCHECS : usage, model (--for ne nomme aucun des modèles installés), model_absent (le rédacteur est installé seul, sans
        modèle d'image pour qui écrire), busy (une image se rend ou attend), writer_absent (aucun modèle installé n'a de
        rédacteur : install writer), writer_busy (un autre rewrite ou describe est en cours), link (la session avec
        l'autre Mac est coupée), cancelled, prompt_too_long, writer_failed (il a échoué ou n'a rien écrit ; "message" dit pourquoi), et
        les codes du moteur (insufficient_memory : aucun plan ne tient dans la mémoire de ce Mac ;
        engine_stopped : le processus du moteur a dépassé le budget de ce Mac, ou planté — le
        geste suivant en lance un autre).
        """),

        "describe": Page(en: """
        silicontrol describe <image|i7> [--for ID]

        The writer looks at an image and writes the prompt that would make it, in the manner of the model it is aimed at.
        IMAGE is an image of the history (i7, as « history » names them) or a file — whatever macOS reads, its orientation
        applied, its transparency laid over white. Same writer, same refusals and same lines as « rewrite » (help rewrite);
        the verdict has "image" (the history name, or the path).

          silicontrol describe i7
          silicontrol describe photo.jpg --for anima

          {"ok": true, "gesture": "describe", "for": "z-image", "image": "i7", "text": "A woman…", "tokens": 138}

        In the line itself, « Describe » on an image: silicontrol lab describe (help lab).

        --for ID   as in « rewrite ».
        FAILURES: those of « rewrite »; ref (the file is unreadable or missing, or not an image); unknown_image (an i… that is
        not in the history).
        """, fr: """
        silicontrol describe <image|i7> [--for ID]

        Le rédacteur regarde une image et écrit le prompt qui la ferait, à la manière du modèle visé. IMAGE est une image de
        l'historique (i7, comme « history » les nomme) ou un fichier — tout ce que macOS lit, son orientation appliquée, sa
        transparence posée sur du blanc. Même rédacteur, mêmes refus et mêmes lignes que « rewrite » (help rewrite) ; le
        verdict a "image" (le nom de l'historique, ou le chemin).

          silicontrol describe i7
          silicontrol describe photo.jpg --for anima

          {"ok": true, "gesture": "describe", "for": "z-image", "image": "i7", "text": "A woman…", "tokens": 138}

        Dans la ligne même, « Décrire » sur une image : silicontrol lab describe (help lab).

        --for ID   comme dans « rewrite ».
        ÉCHECS : ceux de « rewrite » ; ref (le fichier est illisible ou absent, ou n'est pas une image) ; unknown_image (un i…
        qui n'est pas dans l'historique).
        """),
    ]
}
