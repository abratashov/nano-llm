require_relative "tokenizer"
require_relative "dataset"
require_relative "conversation_encoder"
require_relative "embedding"
require_relative "positional_encoding"
require_relative "multi_head_attention"
require_relative "feed_forward"
require_relative "transformer_block"
require_relative "decoder_only_transformer"
require_relative "language_model_loss"
require_relative "sgd"
require_relative "trainer"
require_relative "evaluation"
require_relative "text_generator"

module NanoLLM
  class Experiment
    attr_reader :tokenizer, :model, :training_history, :results

    def initialize(embedding_dim: 8, num_heads: 2, hidden_dim: 16, context_length: 64,
                   epochs: 40, learning_rate: 0.01, seed: 42)
      @config = { embedding_dim: embedding_dim, num_heads: num_heads, hidden_dim: hidden_dim,
                  context_length: context_length, epochs: epochs, learning_rate: learning_rate, seed: seed }
      validate_config!
    end

    def run(train_path:, validation_path:, test_path: nil)
      train_data = Dataset.load(train_path)
      validation_data = Dataset.load(validation_path)
      test_data = test_path && Dataset.load(test_path)

      # Build vocabulary from training text only to avoid validation/test leakage.
      @tokenizer = Tokenizer.new.build(train_data.texts)
      encoder = ConversationEncoder.new(tokenizer: @tokenizer)
      train_sequences = encoder.encode_dataset(train_data)
      validation_sequences = encoder.encode_dataset(validation_data)
      test_sequences = test_data && encoder.encode_dataset(test_data)
      all_sequences = train_sequences + validation_sequences + (test_sequences || [])
      longest = all_sequences.map(&:length).max
      if longest > @config[:context_length]
        raise ArgumentError, "context_length #{@config[:context_length]} is shorter than the longest encoded sequence (#{longest})"
      end

      @model = build_model
      loss = LanguageModelLoss.new(ignore_index: @tokenizer.token_to_id["<PAD>"])
      evaluator = Evaluation.new(model: @model, loss_function: loss)
      before = evaluator.evaluate(train_sequences)
      validation_before = evaluator.evaluate(validation_sequences)

      trainer = Trainer.new(model: @model, loss_function: loss,
                            optimizer: SGD.new(learning_rate: @config[:learning_rate]),
                            epochs: @config[:epochs])
      @training_history = trainer.fit(train_sequences, validation_sequences: validation_sequences)

      after = evaluator.evaluate(train_sequences)
      validation_after = evaluator.evaluate(validation_sequences)
      test_after = test_sequences && evaluator.evaluate(test_sequences)
      generator = TextGenerator.new(model: @model, seed: @config[:seed], context_length: @config[:context_length])
      first_user_message = validation_data.conversations.first.find { |message| message[:role] == "user" }
      sample_prompt = @tokenizer.encode("<BOS> <USER> #{first_user_message[:content]} <SEP> <ASSISTANT>")
      generated = generator.generate(prompt: sample_prompt, max_new_tokens: 12, strategy: :greedy,
                                     eos_token_id: @tokenizer.token_to_id["<EOS>"])

      @results = {
        vocabulary_size: @tokenizer.vocabulary.length,
        training_examples: train_sequences.length,
        validation_examples: validation_sequences.length,
        test_examples: test_sequences&.length,
        train_before: before,
        train_after: after,
        validation_before: validation_before,
        validation_after: validation_after,
        test_after: test_after,
        generated_token_ids: generated,
        generated_text: @tokenizer.decode(generated, skip_special_tokens: true),
        epochs: @training_history.length
      }
    end

    private

    def build_model
      dim = @config[:embedding_dim]
      embedding = Embedding.new(vocab_size: @tokenizer.vocabulary.length, embedding_dim: dim, seed: @config[:seed])
      positional = PositionalEncoding.new(embedding_dim: dim, max_length: @config[:context_length])
      attention = MultiHeadAttention.new(embedding_dim: dim, num_heads: @config[:num_heads], seed: @config[:seed] + 1)
      feed_forward = FeedForward.new(input_dim: dim, hidden_dim: @config[:hidden_dim], seed: @config[:seed] + 2)
      block = TransformerBlock.new(embedding_dim: dim, attention: attention, feed_forward: feed_forward)
      DecoderOnlyTransformer.new(vocab_size: @tokenizer.vocabulary.length, embedding_dim: dim,
                                 embedding: embedding, positional_encoding: positional, blocks: [block],
                                 seed: @config[:seed] + 3)
    end

    def validate_config!
      %i[embedding_dim num_heads hidden_dim context_length epochs].each do |key|
        value = @config[key]
        raise ArgumentError, "#{key} must be a positive integer" unless value.is_a?(Integer) && value.positive?
      end
      raise ArgumentError, "embedding_dim must be divisible by num_heads" unless (@config[:embedding_dim] % @config[:num_heads]).zero?
      value = @config[:learning_rate]
      raise ArgumentError, "learning_rate must be positive and finite" unless value.is_a?(Numeric) && value.positive? && value.finite?
    end
  end
end
