// How the prompt writer writes for MiniMax-H3-Image (`PromptWriterInstructions`).

extension PromptWriterInstructions.Style {
    package static let h3Image = PromptWriterInstructions.Style(
        // The README asks for "a detailed English description of the whole image" (its "Full Workflow"), and its own
        // expander's output for the published example (`examples/revised_prompt.t2i.txt`) is one paragraph that places
        // every object (center, left, upper right…), then the light and its direction, then the atmosphere: 256 words, 326
        // tokens. The length asked is that one, over the 200 tokens under which a render writes a prompt out
        // (`FamilyTraits.shortPrompt`); it is not always reached (30/11: 145 words, 183 tokens), and the text Rewrite left
        // is not written again (`PromptWriterInstructions.shortPrompt`). Asked in sentences, each a new thing
        // seen: one comma-chained sentence ran its last 350 words round a cycle (26/11, before the presence penalty).
        rewrite: "Write in English, 8 to 12 plain sentences in one paragraph, no bullets, about 200 to 260 words. "
            + "First the kind of image (photograph, painting, illustration) and the point of view; then each subject with its "
            + "attributes and its place in the frame (in the center, to the left, at the upper right); then the background; then "
            + "the light and where it comes from; last the atmosphere, in one sentence. Each sentence says something new and "
            + "visible: never repeat an idea, never describe what is absent, never add objects, props, characters or animals "
            + "the text does not imply. Quoted text keeps straight double quotes (\"), not curly ones. "
            + "A very short text, even a single word, still becomes the full paragraph.",
        describe: "Write in English, one detailed paragraph, no bullets: the kind of image and the point of view, each subject "
            + "with its attributes and its place in the frame, the background, the light and its direction, the atmosphere. "
            + "Under 350 words.")
}
