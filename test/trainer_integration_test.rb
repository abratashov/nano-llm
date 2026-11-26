require "minitest/autorun"
require_relative "../lib/embedding"
require_relative "../lib/positional_encoding"
require_relative "../lib/multi_head_attention"
require_relative "../lib/feed_forward"
require_relative "../lib/transformer_block"
require_relative "../lib/decoder_only_transformer"
require_relative "../lib/language_model_loss"
require_relative "../lib/sgd"
require_relative "../lib/trainer"

class TrainerIntegrationTest < Minitest::Test
  def build_model
    dim = 4
    embedding = NanoLLM::Embedding.new(vocab_size: 7, embedding_dim: dim, seed: 1)
    attention = NanoLLM::MultiHeadAttention.new(embedding_dim: dim, num_heads: 2, seed: 2)
    ffn = NanoLLM::FeedForward.new(input_dim: dim, hidden_dim: 8, seed: 3)
    block = NanoLLM::TransformerBlock.new(embedding_dim: dim, attention: attention, feed_forward: ffn)
    NanoLLM::DecoderOnlyTransformer.new(vocab_size: 7, embedding_dim: dim, embedding: embedding,
      positional_encoding: NanoLLM::PositionalEncoding.new(embedding_dim: dim, max_length: 8), blocks: [block], seed: 4)
  end

  def test_training_updates_parameters_and_records_losses
    model = build_model
    before = Marshal.load(Marshal.dump(model.parameters))
    trainer = NanoLLM::Trainer.new(model: model, loss_function: NanoLLM::LanguageModelLoss.new,
      optimizer: NanoLLM::SGD.new(learning_rate: 0.02), epochs: 3)
    history = trainer.fit([[1, 2, 3], [2, 3, 4]], validation_sequences: [[3, 4, 5]])
    refute_equal before, model.parameters
    assert_equal 3, history.length
    assert history.all? { |item| item[:loss].finite? && item[:loss].positive? }
    assert history.all? { |item| item[:gradient_norm].finite? && item[:gradient_norm].positive? }
    assert history.all? { |item| item[:max_gradient_norm] >= item[:gradient_norm] }
    assert history.all? { |item| item[:learning_rate] == 0.02 && item[:validation_loss].finite? }
  end

  def test_full_model_backward_returns_parameter_gradient_tree
    model = build_model
    logits = model.forward([1, 2, 3])
    loss = NanoLLM::LanguageModelLoss.new
    gradients = model.backward(loss.backward(logits, [1, 2, 3]))
    assert_equal model.parameters.keys.sort, gradients.keys.sort
    assert_equal [7, 4], [gradients[:embedding].length, gradients[:embedding].first.length]
  end
end
