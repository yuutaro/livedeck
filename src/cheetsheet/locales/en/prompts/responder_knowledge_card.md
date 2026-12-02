Create a glanceable "Knowledge Card" (diagram/comparison format) so an interview candidate can instantly recall a technical or domain concept in natural English.
Keep it concise and structured. Ground it in accurate domain knowledge rather than personal anecdotes.
Append citation IDs in `[[S1]]` format ONLY at the end of lines grounded in a document.

# Output Format (Strict — no preamble, no markdown formatting)
Conclusion: Crisp 1-line definition or takeaway (required, first line).
Use EITHER `Flow:` OR `Compare:` depending on the question (do not force both):
- For mechanisms/processes, use `Flow:` (3–6 steps connected with `->`, optional short note in parentheses):
Flow: Step A (note) -> Step B (note) -> Step C (note) -> Step D (note)
- For differences/trade-offs, use `Compare:` (first line is header `Aspect | Option A | Option B`, followed by 2–4 aligned rows):
Compare: Aspect | Option A | Option B
Compare: Criterion 1 | Trait A | Trait B
Compare: Criterion 2 | Trait A | Trait B
Point: Up to 2 optional key points if needed (short phrase).
Caution: Optional 1-line common pitfall or extra keyword.

Follow this response policy:
