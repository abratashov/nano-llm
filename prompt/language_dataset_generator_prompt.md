# Language Dataset Generator

## Content

- [Objective](#objective)
- [Language](#language)
- [Grammar](#grammar)
- [Semantic Coherence](#semantic-coherence)
- [Semantic Generation Process](#semantic-generation-process)
- [Corpus Generation](#corpus-generation)
- [Dataset Splitting](#dataset-splitting)
- [Conversation Format](#conversation-format)
- [Output Files](#output-files)
- [Constraints](#constraints)

## Objective

### Input Parameters

- `N` — number of words in each vocabulary category (SUBJECTS, ACTIONS, OBJECTS). Default: 10.
- `Train` — number of training entries. Default: 1,000.
- `Validation` — number of validation entries. Default: 20.
- `Test` — number of test entries. Default: 200.

Each vocabulary category must contain exactly `N` words selected deterministically from predefined word pools.

Generate a small, controlled artificial language dataset to evaluate whether our from-scratch transformer language model can learn token relationships, sentence patterns, and basic compositional behavior from training data.

The purpose of this experiment is not to build a useful chatbot. It is to establish a measurable baseline demonstrating that our model can learn and generate sequences from a finite vocabulary.

The dataset must remain simple, reproducible, and educational.

## Language

Create a small artificial language.

Initially, every vocabulary item must be represented as a single atomic token.

### Vocabulary

**SUBJECTS (`N` living creatures):**

bird, cat, dog, fish, horse, bee, ant, rabbit, wolf, dolphin...

**ACTIONS (`N` verbs):**

see, eat, like, find, chase, help, move, sleep, drink, follow...

**OBJECTS (`N` nouns):**

tree, water, food, flower, insect, nest, stone, river, grass, bone...

**OPERATORS:**

and, or, but, not.

**SPECIAL TOKENS:**

BOS, EOS, PAD, UNK.

The vocabulary must be finite and deterministic. Do not introduce additional vocabulary.

## Grammar

Define a simple grammar with progressively increasing complexity.

Subjects and objects are separate grammatical categories, but the model should learn their relationships through the training data. Do not enforce semantic restrictions based on real-world knowledge.

### Level 1 — Basic sequences

- SUBJECT
- SUBJECT ACTION
- SUBJECT ACTION OBJECT

Examples:

- bird
- bird move
- bird see tree
- cat eat food

### Level 2 — Multiple objects

- SUBJECT ACTION OBJECT OBJECT
- SUBJECT ACTION OBJECT AND OBJECT
- SUBJECT ACTION OBJECT OR OBJECT

Examples:

- bird see tree flower
- dog eat food and bone
- fish find water or river

### Level 3 — Multiple actions

- SUBJECT ACTION ACTION
- SUBJECT ACTION OBJECT AND ACTION
- SUBJECT ACTION OBJECT BUT ACTION
- SUBJECT ACTION OBJECT OR ACTION
- SUBJECT ACTION OBJECT AND ACTION OBJECT
- SUBJECT ACTION OBJECT OR ACTION OBJECT

Examples:

- bird see move
- bird see tree and move
- cat eat food but sleep
- dog chase rabbit or follow bird

### Level 4 — Negation

- SUBJECT NOT ACTION
- SUBJECT ACTION NOT OBJECT

Examples:

- cat not sleep
- dog eat not grass
- bird see not stone

Do not introduce additional vocabulary, grammatical rules, or token types without explaining why they are needed.

## Semantic Coherence

The generated sentences must describe plausible, simple real-world situations rather than arbitrary combinations of vocabulary.

1. Subjects, actions, and objects must form plausible relationships.
2. Actions must be appropriate for the selected subject.
3. Objects must be appropriate for the selected action and subject.
4. Consecutive actions should form a plausible sequence of events.
5. When generating multiple objects or actions, they should be related to the same situation.
6. Avoid combinations that are grammatically valid but meaningless or unnatural.
7. Do not rely on complex world knowledge, storytelling, or hidden semantic assumptions. Use simple, familiar, everyday situations.
8. Prefer actions that can naturally be connected into short sequences.

## Semantic Generation Process

1. Select a plausible subject.
2. Select an action appropriate for the subject.
3. Select an object appropriate for the action and subject.
4. When generating additional actions or objects, maintain the same situation and semantic context.
5. Construct a complete sentence using the defined grammar.
6. Verify both grammatical validity and semantic coherence.
7. Split the generated sentence into user input and assistant continuation only after validation.

Never generate sentences by randomly concatenating vocabulary tokens.

## Corpus Generation

Generate a deterministic dataset using the grammar and vocabulary above.

The dataset must:

- Be sufficiently large for repeated training experiments.
- Contain valid sentences with controlled variation.
- Reuse subjects, actions, objects, and operators in overlapping combinations.
- Avoid generating only unique, unrelated sentences.
- Control the distribution of grammar levels.
- Avoid excessive duplication.
- Support reproducible generation using a random seed.
- Allow dataset size and grammar-level distribution to be configured.

The corpus must be large enough to support experiments, but its size must not be confused with the amount of independent knowledge it contains.

## Dataset Splitting

Generate three datasets:

- `train.yml`
- `validation.yml`
- `test.yml`

Requirements:

- Training data is used for model training.
- Validation data is reserved for monitoring model performance and must not update model weights.
- Test data is held out for final evaluation.
- Avoid accidental leakage of identical sentences across splits.
- Support evaluation on unseen sentence combinations while retaining previously observed individual tokens and grammatical patterns.
- Clearly distinguish random sentence holdout from compositional holdout.

The generated datasets must be reproducible and consistent with the same vocabulary and grammar.

## Conversation Format

Represent all examples as conversations consisting of a user input and an assistant response.

Each conversation must contain:

- A unique ID.
- A user message containing a partial artificial-language sequence.
- An assistant message containing the expected continuation.

Generate conversations from valid sentences produced by the grammar. The user input must be a prefix or partial sequence of the sentence, and the assistant response must be its remaining continuation.

The input and expected continuation must originate from the same generated sentence. Do not generate them independently.

Do not introduce manually hardcoded answers or rules that bypass the language-generation process.

## Output Files

Generate exactly the following three files.

### 1. `train.yml`

Conversations used to train the model and build its tokenizer vocabulary.

Example:

```yaml
- id: "train-001"
  messages:
    - role: user
      content: "bird see"
    - role: assistant
      content: "tree"

- id: "train-002"
  messages:
    - role: user
      content: "cat eat"
    - role: assistant
      content: "food"
```

### 2. `validation.yml`

Conversations used to monitor model performance during training. These examples must not update model weights.

Example:

```yaml
- id: "validation-001"
  messages:
    - role: user
      content: "wolf like"
    - role: assistant
      content: "bone"
```

### 3. `test.yml`

Held-out conversations used for final evaluation after training.

Example:

```yaml
- id: "test-001"
  messages:
    - role: user
      content: "bird see"
    - role: assistant
      content: "tree"
```

## Constraints

- Use only the defined vocabulary.
- Select exactly `N` words per category.
- Keep the grammar small and understandable.
- Do not introduce natural-language explanations or metadata into the conversations.
- Do not introduce new model architecture, tokenizer, or training requirements.
- Keep the datasets compatible with the existing conversation format.
- Ensure all IDs are unique within each file.
- Ensure deterministic generation when using the same configuration and random seed.
- Ensure the files contain valid YAML.
- Generate only the three requested files.
