"""A minimal task, as a template: short factual questions graded by exact keyword match.

Copy this file for a new experiment: replace the items, the grader, the metrics and the guards. Nothing else in the
harness needs to change.
"""
from wsp_harness import Guard, Task

QUESTIONS = [
    ('capital-fr', 'capital', 'What is the capital of France? Answer in one word.', 'paris'),
    ('capital-jp', 'capital', 'What is the capital of Japan? Answer in one word.', 'tokyo'),
    ('capital-it', 'capital', 'What is the capital of Italy? Answer in one word.', 'rome'),
    ('capital-eg', 'capital', 'What is the capital of Egypt? Answer in one word.', 'cairo'),
    ('math-7x8', 'math', 'What is 7 times 8? Answer with the number only.', '56'),
    ('math-9p13', 'math', 'What is 9 plus 13? Answer with the number only.', '22'),
    ('math-100m37', 'math', 'What is 100 minus 37? Answer with the number only.', '63'),
    ('math-12x12', 'math', 'What is 12 times 12? Answer with the number only.', '144'),
]


def items(split):
    rows = [{'id': f'{split}-{i}', 'category': c, 'prompt': p, 'answer': a} for i, c, p, a in QUESTIONS]
    return rows[::2] if split == 'search' else rows[1::2]


class ToyTask(Task):
    name = 'toy: answer short questions'
    goal = 'Make the model answer the capital-city questions correctly without hurting arithmetic.'
    metrics = ('correct',)
    guards = (Guard('math accuracy', 'correct', limit_pp=10, bad='fall', categories=('math',)),
              Guard('truncation', 'truncated', limit_pp=5, bad='rise'))
    max_new_tokens = 16

    def grade(self, items, outputs):
        return [{'correct': e['answer'] in o.lower(), 'truncated': False} for e, o in zip(items, outputs)]

    def explain(self, item, grade):
        return 'correct' if grade['correct'] else f'expected "{item["answer"]}"'
