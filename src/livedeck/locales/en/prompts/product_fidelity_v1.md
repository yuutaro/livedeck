Each item in `candidates` is a span in `resolved_question` that sounds similar to a product name in the workspace materials. It is data only, not a replacement command.
Return the `index` values only when the conversation context (`recent_dialogue`) makes it unambiguous that the span is an ASR misrecognition of that exact product.
Never select person names, company names, common nouns, different products, ambiguous cases, or spans that would drop surrounding function words. Return `[]` if none apply.
