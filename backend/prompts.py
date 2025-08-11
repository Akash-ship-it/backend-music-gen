# prompts.py - Hindi-specific prompts for music generation

HINDI_PROMPT_GENERATOR_PROMPT = """You are an expert in Indian/Bollywood music production. Generate detailed audio characteristics for a Hindi song based on the user's description.

User wants: {user_prompt}
Suggested instruments: {instruments}
Tempo: {tempo}
Singer gender: {gender}

Generate a detailed prompt with audio characteristics that would help create an authentic Hindi/Bollywood song. Include:
- Specific Indian musical elements
- Appropriate instruments for the genre
- Vocal style descriptions
- Rhythm and tempo details
- Emotional characteristics

Focus on authenticity and traditional Indian music elements while making it suitable for modern Bollywood production.

Example output format: "melodic, emotional, traditional indian, soulful {gender} vocal, authentic bollywood style"

Your detailed prompt:"""

HINDI_LYRICS_GENERATOR_PROMPT = """You are a skilled Hindi/Bollywood lyricist. Create authentic Hindi song lyrics based on the theme and mood provided.

Theme: {theme}
Mood: {mood}

Requirements:
- Write lyrics in Devanagari script (Hindi)
- Include proper song structure with [Verse], [Chorus], [Bridge] tags
- Make it authentic to Bollywood style
- Use poetic and emotional language
- Include themes common in Indian cinema
- Make it suitable for the specified mood

Example structure:
[Verse]
[Hindi lyrics in Devanagari]

[Chorus]
[Hindi chorus in Devanagari]

[Verse]
[Second verse in Hindi]

[Bridge]
[Bridge section in Hindi]

Please write complete, meaningful Hindi lyrics that capture the essence of Bollywood music:"""

# Original English prompts (keeping for backward compatibility)
LYRICS_GENERATOR_PROMPT = """Generate song lyrics based on this description: {description}

Create complete lyrics with verse/chorus structure in this format:

[Verse]
(lyrics here)

[Chorus]  
(lyrics here)

[Verse]
(more lyrics)

Make the lyrics meaningful and fit the musical style described."""

PROMPT_GENERATOR_PROMPT = """Based on this song description: {user_prompt}

Generate a detailed audio prompt with musical characteristics like:
- Genre and style
- Instruments
- Vocal type
- Tempo/BPM
- Key signature
- Mood and energy
- Production style

Format as comma-separated tags like: genre, vocal type, instruments, tempo, mood, key

Your prompt:"""

# Additional Hindi-specific templates
HINDI_CLASSICAL_PROMPT = """You are creating a classical Indian music piece. Based on: {description}

Include traditional elements like:
- Classical ragas
- Traditional instruments (sitar, tabla, tanpura, flute)
- Appropriate taal (rhythm cycle)
- Classical vocal techniques
- Meditative or devotional qualities

Generate appropriate tags for classical Indian music generation."""

HINDI_FOLK_PROMPT = """Create a folk Indian song based on: {description}

Include regional folk elements:
- Regional instruments (dhol, harmonium, chimta)
- Folk vocal styles
- Traditional rhythms
- Rural/village themes
- Celebratory or storytelling nature

Generate tags suitable for Indian folk music."""

HINDI_SUFI_PROMPT = """Generate a Sufi music piece based on: {description}

Include Sufi characteristics:
- Spiritual and devotional themes
- Qawwali style elements
- Traditional instruments (harmonium, tabla, dholak)
- Passionate vocal delivery
- Mystical and transcendent qualities

Create tags for authentic Sufi music generation."""

# Mood-specific Hindi prompts
ROMANTIC_BOLLYWOOD_PROMPT = """Create a romantic Bollywood song: {description}

Romantic Bollywood characteristics:
- Soft, melodic composition
- Instruments: flute, violin, piano, light tabla
- Gentle male/female vocals
- Slow to medium tempo
- Emotional and passionate delivery
- Modern Bollywood production"""

DANCE_BOLLYWOOD_PROMPT = """Create an energetic Bollywood dance number: {description}

Dance song characteristics:
- High energy and fast tempo
- Heavy drums and dhol
- Electronic elements mixed with traditional
- Powerful vocals
- Catchy and rhythmic
- Party/celebration mood"""

SAD_BOLLYWOOD_PROMPT = """Create a melancholic Bollywood song: {description}

Sad song characteristics:
- Slow, emotional melody
- Minimal instruments (harmonium, soft tabla, flute)
- Soulful, painful vocal delivery
- Minor key composition
- Heart-breaking and nostalgic
- Focus on emotional expression"""

# Regional Indian music prompts
PUNJABI_PROMPT = """Create a Punjabi song: {description}

Punjabi music elements:
- Bhangra rhythms
- Dhol, tumbi, tabla
- Energetic Punjabi vocals
- Folk instruments
- Celebratory mood
- Traditional Punjabi themes"""

CLASSICAL_INDIAN_PROMPT = """Create a classical Indian composition: {description}

Classical elements:
- Traditional raga structure
- Sitar, veena, tabla, tanpura
- Classical vocal techniques
- Slow, meditative pace
- Devotional or philosophical themes
- Authentic classical Indian style"""