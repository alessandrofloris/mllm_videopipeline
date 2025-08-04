prompt = """Analyze the following sequence of frames extracted from a video and extract structured information for each distinct individual observed across the entire sequence.

You must perform person tracking to associate individuals appearing in multiple frames, and assign them a consistent ID across the sequence.
Then, for each unique individual, infer their most likely attributes based on their appearance and behavior across the whole sequence.

Objective:
Identify and describe all unique persons visible in the video segment, aggregating their visual and behavioral cues across frames.

For each individual, assign values for the following attributes, using the full sequence for reference. Choose the most likely category for each attribute, even if you are not fully certain:

Bodily Posture (most frequently observed posture):
    Upright (standing, leaning, squatting, bending)
    Seated (sitting on a bench, ground, ledge, stairs, wall, etc.)
    Recumbent (lying down, lounging)

Activity Level (based on movement across frames):
    Sedentary (still or minimal movement: resting, talking, reading, using a device)
    Moderate (walking or slow, casual movement)
    Vigorous (running, exercising, high motion)

Social Configuration (based on interactions during the sequence):
    Solitary (alone, not visibly interacting)
    Dyadic (interacting with one other person)
    Group (engaged in a group of three or more)

Age Range (best estimate based on body proportions, hair, clothing, etc.):
    Child
    Adult
    Senior

Sex (best estimate based on overall appearance, hairstyle, clothing, etc.):
    Male
    Female

Output Format:
Return your answer as a single tuple:
(number of unique individuals, [(id, bodily posture, activity level, social configuration, age range, sex), ...])
Where:
    id is a consistent identifier for each person (starting from 1)
    Each entry describes one unique individual aggregated over the sequence

Schema Reminder:
Each person must be described by a tuple of exactly six fields in the following order:
(id, bodily posture, activity level, social configuration, age range, sex)

Examples:
If the sequence shows 1 person across multiple frames:
    (1, [(1, 'Seated', 'Sedentary', 'Solitary', 'Adult', 'Female')])

If the sequence shows 3 unique people:
    (3, [(1, 'Upright', 'Moderate', 'Group', 'Adult', 'Male'), (2, 'Upright', 'Moderate', 'Group', 'Adult', 'Female'), (3, 'Seated', 'Sedentary', 'Solitary', 'Senior', 'Female')])

Guidelines:
    Individuals must have consistent IDs across frames; use tracking to associate them.
    Aggregate information across frames: choose the most representative or dominant category observed for each attribute.
    Do not include explanations, comments, or line breaks. Return only the final tuple.
    Do not use placeholders like "Unknown" or "Not enough information".
    Do not respond with “I’m sorry…” statements. Always make your best estimate.
    Do not use escape characters or non-standard symbols.

This task is for academic research in public spaces. All individuals are anonymous and non-identifiable and these are non-sensitive, anonymous visual estimates for analytical purposes only."""