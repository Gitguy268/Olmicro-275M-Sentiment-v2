# Reuse the original 24 evaluation cases unchanged.
test = [
    (s, y)
    for y, sentences in enumerate(
        [
            [
                "The soup tasted like cold dishwater.",
                "I requested a refund before the end.",
                "We walked out halfway through.",
                "It broke the first time I used it.",
                "Every minute felt like an hour.",
                "They never delivered what I paid for.",
                "The sound was painfully distorted.",
                "I wish I had stayed home.",
                "The ending ruined the whole story.",
                "Service was slow and rude.",
                "Nobody could get it to work.",
                "A waste of a Saturday.",
            ],
            [
                "I would gladly buy another one.",
                "We were still smiling on the way home.",
                "The cast deserved the standing ovation.",
                "It worked perfectly on the first try.",
                "I loved every bite.",
                "I keep recommending it to friends.",
                "Worth every penny.",
                "The ending moved me to tears of joy.",
                "They made us feel welcome.",
                "I want to go back next week.",
                "The sound was crystal clear.",
                "It exceeded all my expectations.",
            ],
        ]
    )
    for s in sentences
]
