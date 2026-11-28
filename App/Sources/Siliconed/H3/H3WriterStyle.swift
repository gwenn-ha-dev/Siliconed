// How the prompt writer writes for MiniMax H3 (`PromptWriterInstructions`).

extension PromptWriterInstructions.Style {
    package static let h3 = PromptWriterInstructions.Style(
        // The publisher's guide (`docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md`, its T2VA case): three fields, the
        // description along the timeline by shots, the camera as motion type + amplitude + speed, a line spoken as
        // `<d>[Language] …</d>` after its speaker, then the soundscape and the music the characters do not hear.
        rewrite: "Write in English, in three fields, each on its own paragraph: "
            + "\"integrated_multimodal_description: [Shot 1] …\" describes the video along its timeline — the kind of footage, the "
            + "framing, the camera's motion with its amplitude and speed, each subject with its attributes and actions, the "
            + "setting, the light — a new [Shot N] at each cut with its time (\"At 00:05.000, the camera cuts to …\"), a "
            + "speaker introduced with their voice, a spoken line as <d>[Language] the words</d>; "
            + "\"overall_soundscape: …\" the ambient sound, the sounds of the actions, the non-verbal human sounds; "
            + "\"non_diegetic_music: …\" the music only the audience hears, or \"None.\". "
            + "About 150 to 250 words in all. Never add characters or events the text does not imply.",
        describe: "Write in English, one detailed paragraph, no bullets: the kind of footage, the framing, each subject with its "
            + "attributes and its place in the frame, the setting, the light, the atmosphere. Under 300 words.")
}
