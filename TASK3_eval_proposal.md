# Task 3: Proposed evaluation task — "Read it back": verifying spoken account numbers in Hinglish call audio

**What the agent must do.** The agent gets a 20–60 second recording of a real
Indian customer-support call in Hindi-English code-mix, plus the CRM record for that
customer. It must extract the 10–12 digit account or policy number the caller reads
out and output it as digits. Callers often mix "do", "two", "double nine", "saat"
and "seven" in one number, correct themselves ("nahi nahi, 4 3 not 3 4"), or have the
agent read it back. The agent must also say MATCH or MISMATCH against the CRM record,
and give the timestamp of the final, corrected reading.

**Why a frontier agent would likely fail.** Standard speech-to-text pipelines
normalise numbers per language. On my own Hinglish ASR work, a ~16% WER hid digit
substitutions that broke exactly these numbers: the overall metric looked fine while
the field that matters was wrong. Agents also tend to take the first reading instead
of the corrected one. They also skip mixed-language multipliers like "double", "teen
baar", and "dus" read as one token.

**How success is verified automatically.** The grader does an exact string match of
the extracted digits against a held-out label, checks the MATCH/MISMATCH flag
(half the items are deliberately mismatched by one digit), and requires the timestamp
to fall within ±1.5 s of the annotated final reading. All three must pass.

**Two ways to pass without really solving it.**
1. Copy the number from the CRM record and always answer MATCH. This is blocked by
   making half the CRM records differ by one digit, so copying scores 50% at best.
   It is also blocked by requiring the timestamp, which the CRM does not contain.
2. Output the longest digit run from a generic ASR transcript. This is blocked by
   including self-corrections and read-backs, where the longest or first run is the
   wrong one. The timestamp check catches answers that ignore the correction.
