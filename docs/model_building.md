# Model building

## Content

- [Where the steps live](#where-the-steps-live)
- [LLM Equation](#llm-equation)
- [LLM Model Building (`bin/build`)](#llm-model-building-binbuild)

Run `bin/build MODEL_NAME` to train a model from its source files under
`artefacts/MODEL_NAME/`. The build reads `config.yml` and the train, validation,
and test datasets under `data/`.

## Where the steps live

- [`bin/build`](../bin/build) — command-line entry point; passes `MODEL_NAME` to
  the build implementation.
- [`lib/cli/build_model.rb`](../lib/cli/build_model.rb) — validates source files,
  starts the builder, and writes the build artifacts.
- [`lib/llm/builder.rb`](../lib/llm/builder.rb) and
  [`lib/llm/builder_runner.rb`](../lib/llm/builder_runner.rb) — coordinate
  configuration and the training/evaluation pipeline.
- [`lib/data/`](../lib/data/) — dataset loading, tokenization, and conversation
  encoding.
- [`lib/core/vector.rb`](../lib/core/vector.rb) — canonical vector operations
  used by matrices, attention, and model components.
- [`lib/core/math.rb`](../lib/core/math.rb) — shared probability, softmax, and
  cross-entropy helpers.
- [`lib/nn/`](../lib/nn/) — model factory and neural-network components.
- [`lib/training/`](../lib/training/) — loss, trainer, optimizers, and learning
  rate scheduling.
- [`lib/evaluation/evaluation.rb`](../lib/evaluation/evaluation.rb) and
  [`lib/runtime/text_generator.rb`](../lib/runtime/text_generator.rb) — evaluation
  and sample generation.
- [`lib/runtime/checkpoint.rb`](../lib/runtime/checkpoint.rb) — checkpoint
  persistence.

## LLM Equation

```
# Building Model
Training(D, θ₀) => LLM(θ*)

D = Training Dataset
θ₀ = Initial Model Parameters
θ* = Optimized Model Parameters

# Chatting
LLM(Q) => A
  Tokenizer(Q) => T
  Transformer(T) => L
  Generator(L) => T'
  Tokenizer(T') => A

Q = User Query
A = Assistant Answer

T = Input Tokens
L = Next-Token Logits
T' = Generated Tokens
```

### LLM Model Building (`bin/build`)

(1) Data / Config => (2) Tokens => (3) Init NN => (4) Trained NN => (5)

#### Main Components

```rb
LLM # Processes input tokens and predicts next-token logits to generate a response
  Tokenizer # Converts text into token IDs and generated token IDs back into text
    Vocabulary Builder # Builds and assigns vocabulary using Word or BPE algorithms
    Text Encoder # Converts input text into token IDs
    Text Decoder # Converts token IDs back into readable text
    Special Tokens # Defines structural tokens for sequences and conversations
    Tokenizer Persistence # Saves and restores tokenizer state
  Decoder-Only Transformer # Processes token sequences through causal attention and predicts next-token logits
    Token Embedding # Converts token IDs into trainable dense vector representations
    Positional Encoding # Adds position information to token embeddings using fixed sinusoidal encodings
    Transformer Blocks # Repeatedly process sequence representations
      Multi-Head Self-Attention # Computes causal attention across multiple heads
      Feed-Forward Network # Applies nonlinear transformations to each token representation
      Residual Connections and Layer Normalization # Preserve information and stabilize representations
    Final Layer Normalization # Normalizes final hidden representations before vocabulary projection
    Output Projection # Converts final normalized hidden states into vocabulary-sized logits for next-token prediction
  Text Generator # Autoregressively generates token sequences from a prompt using model logits
  Model Runtime # Loads model artefacts and initializes chat execution
  Chat Session # Manages conversational interaction, history and response generation
```

#### Components Details

```rb
LLM # Processes input tokens and predicts next-token logits to generate a response

  # Converts text to token and vice versa: hello world => [10, 20]
  Tokenizer # Converts text into token IDs and generated token IDs back into text
    Vocabulary Builder # Builds and assigns vocabulary using Word or BPE algorithms
      Word Vocabulary # Builds vocabulary from token frequency
      BPE Vocabulary # Builds subword vocabulary through iterative pair merging
        Initial Symbol Splitting # Splits words into characters with word-start markers
        Pair Frequency Counting # Counts adjacent symbol pairs
        Most Frequent Pair Selection # Selects the most frequent eligible pair
        Pair Merging # Merges adjacent symbols and records merge rules
        Merge Iteration # Repeats merging until vocabulary limit or frequency threshold
      Frequency Filtering # Applies minimum frequency threshold
      Vocabulary Limiting # Enforces maximum vocabulary size
      Vocabulary Validation and Assignment # Validates vocabulary and assigns token IDs

    Text Encoder # Converts input text into token IDs
      Text Pretokenization # Splits text into words, numbers, punctuation and special tokens; normalizes case
      Word Tokenization # Maps tokens directly to vocabulary entries
      BPE Tokenization # Splits words into symbols and applies learned merges
        Merge Application # Applies learned merge rules in order to encode words into subword tokens
      Unknown Token Handling # Maps missing tokens to UNK

    Text Decoder # Converts token IDs back into readable text
      Token ID Lookup # Maps IDs to vocabulary tokens
      Special Token Filtering # Optionally removes structural tokens
      BPE Reconstruction # Reassembles subword tokens into words during decoding
      Text Detokenization # Restores readable text and punctuation spacing

    Special Tokens # Defines structural tokens for sequences and conversations
      BOS / EOS # Marks sequence boundaries
      USER / ASSISTANT / SEP # Defines conversation message structure
      PAD # Represents padding
      UNK # Represents unknown tokens

    Tokenizer Persistence # Saves and restores tokenizer state
      Serialization # Stores vocabulary, algorithm and BPE merges in JSON
      Loading and Validation # Restores and validates tokenizer state
      Legacy Compatibility # Loads older tokenizer formats

  # Predicts next-token logits for input: hello => world
  Decoder-Only Transformer # Processes token sequences through causal attention and predicts next-token logits
    Token Embedding # Converts token IDs into trainable dense vector representations
      Embedding Weight Initialization # Creates a seeded random embedding matrix scaled by embedding dimension
      Token ID Lookup # Retrieves a token's vector from the embedding matrix
      Sequence Embedding # Converts a sequence of token IDs into a sequence of embedding vectors
      Token ID Validation # Ensures token IDs are valid indices within the vocabulary

    Positional Encoding # Adds position information to token embeddings using fixed sinusoidal encodings
      Position Encoding Generation # Computes sine and cosine values for each position and embedding dimension
      Encoding Storage # Precomputes and stores positional vectors up to the configured maximum sequence length
      Position Lookup # Returns the positional vector for a given token position
      Sequence Encoding # Returns positional vectors for an input sequence length
      Position Validation # Ensures positions and sequence lengths are within the configured context limit

    Transformer Blocks # Repeatedly process sequence representations
      Multi-Head Self-Attention # Computes causal attention across multiple heads
        Query, Key, Value Projections # Projects input vectors into attention representations
        Scaled Dot-Product Attention # Computes attention scores and weighted value vectors
        Causal Masking # Prevents tokens from attending to future positions
        Head Concatenation # Combines attention head outputs
        Output Projection # Maps attention output back to embedding dimension

      Feed-Forward Network # Applies nonlinear transformations to each token representation
        Input Projection # Maps embedding vectors to hidden dimension
        ReLU Activation # Applies nonlinear activation
        Output Projection # Maps hidden representations back to embedding dimension

      Residual Connections and Layer Normalization # Preserve information and stabilize representations
        Pre-Attention Layer Normalization # Normalizes input before attention
        Attention Residual Connection # Adds attention output to original input
        Pre-Feed-Forward Layer Normalization # Normalizes attention residual
        Feed-Forward Residual Connection # Adds feed-forward output to attention residual

    Final Layer Normalization # Normalizes final hidden representations before vocabulary projection
      Mean and Variance Calculation # Computes mean and variance independently for each token vector
      Normalization # Scales vector values using variance and epsilon
      Learnable Scale (Gamma) # Adjusts normalized vector dimensions
      Learnable Shift (Beta) # Adds trainable offsets to normalized vector dimensions
      Backpropagation # Computes input, gamma and beta gradients during training

    Output Projection # Converts final normalized hidden states into vocabulary-sized logits for next-token prediction
      Linear Projection # Applies a trainable linear transformation from embedding dimension to vocabulary size
      Weight Matrix # Maps hidden representations to vocabulary scores
      Bias Vector # Adds trainable per-token offsets to vocabulary scores
      Logit Generation # Produces a score for each vocabulary token at every sequence position
      Backpropagation # Computes gradients for projection weights, bias and input hidden states

  # Gives text sequence including the original prompt: hello => hello world!<EOS>
  Text Generator # Autoregressively generates token sequences from a prompt using model logits
    Prompt Validation # Ensures input is a non-empty sequence of valid vocabulary token IDs
    Context Window Management # Restricts model input to configured context length
    Next-Token Prediction # Runs model forward pass and extracts final-position logits
    Logit Adjustment # Applies repetition penalty and suppresses disallowed tokens
    Token Selection # Selects next token using greedy decoding or sampling
      Temperature Scaling # Controls sampling distribution
      Top-K Filtering # Restricts candidates to highest-scoring tokens
      Top-P Filtering # Restricts candidates by cumulative probability
      Weighted Sampling # Selects token according to candidate probabilities
    Autoregressive Generation # Appends selected tokens and repeats prediction
    Generation Stopping # Stops on EOS or configured stop condition
    Generation Options Validation # Validates generation strategy and sampling parameters
    Output Logits Validation # Ensures model output contains finite logits matching vocabulary size

  # Builds chat session with loaded tokenizer, model and generator
  Model Runtime # Loads model artefacts and initializes chat execution
    Model Asset Loading # Loads tokenizer, configuration and checkpoint
    Model Construction # Builds model from configuration
    Checkpoint Restoration # Restores trained model parameters
    Generator Initialization # Configures Text Generator with model and context settings
    Chat Loop # Reads user input and dispatches messages to Chat Session

  # Gives assistant response as readable text
  Chat Session # Manages conversational interaction, history and response generation
    Conversation History # Stores user and assistant messages
    System Prompt # Adds optional system instructions
    Prompt Construction # Encodes conversation history into model input
    Context Window Management # Trims conversation to fit context and generation limits
    Response Generation # Invokes Text Generator and extracts assistant response
    Answer Retrieval # Retrieves matching answers from dataset before model generation
    Fallback Response # Returns configured fallback when retrieval fails
    Session Reset # Clears conversation history
```


```sh
# 1
# model configuration,
# train / validation / test datasets
# =>
- LLMBuilderConfiguration + LLMBuilderDataPreparation # Validate configuration, load datasets, build tokenizer, encode conversations.

# 2
# tokenized datasets,
# tokenizer, model configuration
# =>
LLMBuilderTrainingOperations + ModelFactory         # Construct DecoderOnlyTransformer and prepare loss and evaluation.

# 3
# initialized model, training datasets,
# optimizer configuration
# =>
LLMBuilderOptimizerConstruction + Trainer           # Train model parameters, accumulate gradients, optimize and validate.

# 4
# trained model, evaluation datasets
# =>
LLMBuilderTrainingOperations                        # Evaluate training, validation and test performance.

# 5
# trained model, generation prompts
# =>
LLMBuilderGenerationOperations                      # Generate sample responses and evaluate text generation.

# 6
# model, tokenizer,
# training and evaluation results
# =>
LLMBuilderResultsAssembly                           # Assemble metrics, dataset statistics, generation results and timings.

# => Completed LLM model artefacts: tokenizer.json + checkpoint.json + config.json + results.json
```
