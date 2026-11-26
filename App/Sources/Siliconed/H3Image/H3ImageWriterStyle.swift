// How the prompt writer writes for MiniMax-H3-Image (`PromptWriterInstructions`).

extension PromptWriterInstructions.Style {
    package static let h3Image = PromptWriterInstructions.Style(
        // The README asks for "a detailed English description of the whole image" (its "Full Workflow"), and its own
        // expander's output for the published example (`examples/revised_prompt.t2i.txt`) is one paragraph that places
        // every object (center, left, upper right…), then the light and its direction, then the atmosphere.
        rewrite: "Write in English, one paragraph, no bullets: a detailed description of the whole image. "
            + "Name the kind of image first (photograph, painting, illustration) and the point of view, then place each subject "
            + "with its attributes (in the center, to the left, at the upper right), then the background, the light and where "
            + "it comes from, and the atmosphere. Describe only what is in the picture, never what is absent. "
            + "Do not add objects, props, characters or animals the text does not imply. "
            + "Quoted text keeps straight double quotes (\"), not curly ones. "
            + "A very short text, even a single word, still becomes a full paragraph. Under 350 words.",
        describe: "Write in English, one detailed paragraph, no bullets: the kind of image and the point of view, each subject "
            + "with its attributes and its place in the frame, the background, the light and its direction, the atmosphere. "
            + "Under 350 words.")
}
