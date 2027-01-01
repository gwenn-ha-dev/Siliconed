// The help's pages of the line: its text and images, the named subjects.

extension RemoteControlHelp {
    static let labPages: [String: Page] = [
        "lab": Page(en: """
        silicontrol lab
        silicontrol lab text "<text>"
        silicontrol lab generate [last|next|now]
        silicontrol lab rewrite [stop|back]
        silicontrol lab describe <n|i7>
        silicontrol lab add <image|i7> …
        silicontrol lab role <n> edited|reference|start|end|none
        silicontrol lab remove <n>

        THE LINE — its text and its source images, where the next render's text and images are
        prepared: what a drop on the canvas, ⌘V, « Add to the Line » and the
        role menus of its images do. Its text is the line's prompt (the recipe of what the window shows, until it is changed: help line); its images are numbered as
        the line shows them, from 1.

          lab                          what it holds: the text, the images and their roles
          lab text "<text>"            its text, as typed in the field (the line's prompt); "" empties it
          lab generate                 a click on « Generate »: what the line holds goes to the queue, a series
                                       whole — then « wait », « status », « history » as after a click.
                                       While an image renders: last (or nothing) behind what waits (⌘↩), next right after
                                       this image (⌥⌘↩), now in its place, that render stopped (⇧⌘↩)
          lab rewrite                  a click on « Rewrite »: the writer develops the prompt in the style of the line's
                                       model, and its text replaces it once whole — a new image begun, that « undo »
                                       undoes. The lines and the refusals of « rewrite » (help rewrite), then the answer
                                       below, with "tokens". No « lab generate » meanwhile; the prompt or the model
                                       changed, or a client that hangs up, stops it
          lab rewrite stop             stops it: the prompt stays as it was
          lab rewrite back             « Back to Mine »: the prompt as it was before the writer
          lab describe N|i7            « Describe » on image N of the line, or on an image of the history, opened first:
                                       the prompt that would make it replaces the line's, as « lab rewrite » does, with
                                       the same answer; stop and back are those of « lab rewrite ». Image N loses its
                                       role (none), and has it again with « lab rewrite back »
          lab add IMAGE|i7 …           files, or images of the history: each takes the role a newcomer
                                       takes — the next place under a model that reads images, Qwen-Image-2.1 or
                                       MiniMax-H3-Image (edited, then references, the subjects the text cites
                                       after them), none elsewhere
          lab role N ROLE              edited · reference (a model "edit": true in « models ») · start (Z-Image, Anima, Krea 2,
                                       MOSS-Image, Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B: the render starts from it, the size takes the model's
                                       format nearest its proportions; MiniMax H3: the video's first frame)
                                       · end (MiniMax H3: the video's last frame) · none. One image to edit,
                                       one start and one end: choosing another sends the previous image to
                                       edit to the references, the previous start or end to none.
          lab remove N                 takes image N out

        A CHANGE OF MODEL never gives a role, nor turns one into another: a reference keeps its role under
        Z-Image, without effect ("used": false), and works again back on a model that reads images. "unused" counts
        what the next render will not read, as the line beside Generate does.

        ANSWER
          {"ok": true, "lab": {"model": "qwen-image-2.1", "text": "@alice on the quay",
            "images": [{"n": 1, "name": "quay.jpg", "width": 1536, "height": 1024, "role": "edited",
                        "used": true}], "rewriting": false, "rewritten": false, "unused": 0}}
          "rewriting": the writer is writing for the line; "rewritten": its prompt is the writer's, as it gave it
        FAILURES: usage, image (no image N), role (a role the line's model lacks), ref (image N cannot be read);
        lab generate: refused (the button is greyed; "message" is the reason said beside it; next
        and now, on a Mac followed, go before this Mac's own renders there, never before another's); lab rewrite: those of « rewrite », and nothing_written (stop
        with nothing under way, back with a prompt that is not the writer's);
        lab describe: those of « describe » (help describe), and image.
        """, fr: """
        silicontrol lab
        silicontrol lab text "<text>"
        silicontrol lab generate [last|next|now]
        silicontrol lab rewrite [stop|back]
        silicontrol lab describe <n|i7>
        silicontrol lab add <image|i7> …
        silicontrol lab role <n> edited|reference|start|end|none
        silicontrol lab remove <n>

        LA LIGNE — son texte et ses images sources, où se préparent le texte et les images du
        prochain rendu : ce que font un dépôt sur le canevas, ⌘V, « Ajouter à
        la ligne » et les menus de rôle de ses images. Son texte est le prompt de la ligne (la recette de ce que la fenêtre montre, tant qu'on ne le change pas : help line) ; ses
        images sont numérotées comme la ligne les montre, à partir de 1.

          lab                          ce qu'il tient : le texte, les images et leurs rôles
          lab text "<texte>"           son texte, comme tapé dans le champ (le prompt de la ligne) ; "" le vide
          lab generate                 un clic sur « Générer » : ce que tient la ligne part en file, une
                                       série entière — puis « wait », « status », « history » comme après un clic.
                                       Pendant un rendu : last (ou rien) derrière ce qui attend (⌘↩), next juste après
                                       cette image (⌥⌘↩), now à sa place, ce rendu arrêté (⇧⌘↩)
          lab rewrite                  un clic sur « Réécrire » : le rédacteur développe le prompt dans le style du modèle de
                                       la ligne, et son texte le remplace une fois entier — une nouvelle image commencée,
                                       que « undo » défait. Les lignes et les refus de « rewrite » (help rewrite), puis la
                                       réponse ci-dessous, avec "tokens". Pas de « lab generate » pendant ce temps ; le
                                       prompt ou le modèle changé, ou un client qui raccroche, l'arrête
          lab rewrite stop             l'arrête : le prompt reste comme il était
          lab rewrite back             « Revenir au mien » : le prompt d'avant le rédacteur
          lab describe N|i7            « Décrire » sur l'image N de la ligne, ou sur une image de l'historique, ouverte
                                       d'abord : le prompt qui la ferait remplace celui de la ligne, comme « lab
                                       rewrite », avec la même réponse ; stop et back sont ceux de « lab rewrite ».
                                       L'image N perd son rôle (none), et le retrouve par « lab rewrite back »
          lab add IMAGE|i7 …           des fichiers, ou des images de l'historique : chacune prend le rôle
                                       d'une arrivante — la place suivante sous un modèle qui lit les images,
                                       Qwen-Image-2.1 ou MiniMax-H3-Image (éditée, puis références, les
                                       sujets que cite le texte après elles), aucun ailleurs
          lab role N RÔLE              edited (à éditer) · reference (un modèle "edit": true dans « models ») · start (Z-Image,
                                       Anima, Krea 2, MOSS-Image, Ideogram 4.6, FLUX.2 klein 4B, FLUX.2 klein 9B : le rendu part d'elle, la taille prend le
                                       format du modèle le plus proche de ses proportions ; MiniMax H3 : la
                                       première image de la vidéo) · end (MiniMax H3 : la dernière image de la
                                       vidéo) · none (aucun). Une image à éditer, un départ et une fin : en
                                       choisir une autre envoie la précédente image à éditer aux références,
                                       le départ ou la fin précédents à aucun.
          lab remove N                 retire l'image N

        UN CHANGEMENT DE MODÈLE ne donne jamais de rôle et n'en change aucun en un autre : une référence
        garde son rôle sous Z-Image, sans effet ("used": false), et resert de retour sous un modèle qui lit les images.
        "unused" compte ce que le prochain rendu ne lira pas, comme la ligne à côté de Générer.

        RÉPONSE
          {"ok": true, "lab": {"model": "qwen-image-2.1", "text": "@alice on the quay",
            "images": [{"n": 1, "name": "quai.jpg", "width": 1536, "height": 1024, "role": "edited",
                        "used": true}], "rewriting": false, "rewritten": false, "unused": 0}}
          "rewriting" : le rédacteur écrit pour la ligne ; "rewritten" : son prompt est celui du rédacteur, tel quel
        ÉCHECS : usage, image (pas d'image N), role (un rôle que le modèle de la ligne n'a pas), ref (l'image N ne se lit
        pas) ; lab generate : refused (le bouton est grisé ; "message" est la raison dite à
        côté ; next et now, sur un Mac suivi, passent devant les rendus de ce Mac-ci là-bas, jamais devant ceux d'un autre) ; lab rewrite : ceux de « rewrite », et nothing_written (stop
        sans rien en cours, back quand le prompt n'est pas celui du rédacteur) ;
        lab describe : ceux de « describe » (help describe), et image.
        """),

        "subjects": Page(en: """
        NAMED SUBJECTS — silicontrol subjects [add … | remove NAME]

        The same library as the window's line's. A subject is a picture (or two of the same subject) with a name, a kind and a frame; the
        prompt cites it as @name, and its pictures go to the model as references, after the --ref
        images. Only for a model that reads images (Qwen-Image-2.1 or MiniMax-H3-Image). No count bounds them: the render is
        refused, before it starts, past its text encoder's longest sequence or the memory ceiling.
        In the app's memory, like the history: the subjects go when the app quits (incognito).

          silicontrol subjects                                     the library
          silicontrol subjects add IMAGE --name NAME --kind KIND [--frame x,y,w,h] [--second IMAGE2]
          silicontrol subjects remove NAME                         forgets it
          silicontrol add --model qwen-image-2.1 "@alice in @red-coat, posing in a library"

        IMAGE and IMAGE2: a file, or an image of the history (i7).
        KIND: person, garment, object, place or style — what the model takes from the picture.
        NAME: letters, digits, - and _ (« red-coat »); @Red-Coat cites it too (case is ignored).
        --frame: the part of the image to look at, in fractions (0,0,1,1 = the whole image).
        The model's prompt (each subject tied to its image) is the job's "model_prompt".

        Answer: {"ok": true, "subjects": [{"name": "alice", "kind": "person", "pictures": [{"frame": [0, 0, 1, 1]}]}]}
        FAILURES: usage, ref (an image unreadable or missing), subject (unknown name, a name taken, a model that reads no image).
        """, fr: """
        SUJETS NOMMÉS — silicontrol subjects [add … | remove NOM]

        La même bibliothèque que celle de la ligne de la fenêtre. Un sujet est une image (ou deux du même sujet) avec un nom, un genre et
        un cadre ; le prompt le cite par @nom, et ses images vont au modèle comme références, après
        celles des --ref. Seulement pour un modèle qui lit les images (Qwen-Image-2.1 ou MiniMax-H3-Image). Aucun nombre ne
        les borne : le rendu est refusé, avant de commencer, au-delà de la plus longue séquence de son encodeur de texte ou
        du plafond de mémoire. En mémoire dans l'app, comme l'historique : les sujets partent quand l'app quitte
        (incognito).

          silicontrol subjects                                     la bibliothèque
          silicontrol subjects add IMAGE --name NOM --kind GENRE [--frame x,y,l,h] [--second IMAGE2]
          silicontrol subjects remove NOM                          l'oublie
          silicontrol add --model qwen-image-2.1 "@alice in @red-coat, posing in a library"

        IMAGE et IMAGE2 : un fichier, ou une image de l'historique (i7).
        GENRE : person, garment, object, place ou style — ce que le modèle prend de l'image.
        NOM : lettres, chiffres, - et _ (« red-coat ») ; @Red-Coat le cite aussi (casse ignorée).
        --frame : la partie de l'image à regarder, en fractions (0,0,1,1 = l'image entière).
        Le prompt du modèle (chaque sujet relié à son image) est le "model_prompt" de la tâche.

        Réponse : {"ok": true, "subjects": [{"name": "alice", "kind": "person", "pictures": [{"frame": [0, 0, 1, 1]}]}]}
        ÉCHECS : usage, ref (image illisible ou absente), subject (nom inconnu ou déjà pris, modèle qui ne lit pas d'image).
        """),
    ]
}
